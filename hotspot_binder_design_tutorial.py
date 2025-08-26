# import general
import os
import logging
import sys

# import protflow
from protflow.poses import Poses
from protflow.jobstarters import SbatchArrayJobstarter
# metrics
from protflow.metrics.tmscore import TMalign
from protflow.metrics.dssp import DSSP
from protflow.metrics.ligand import LigandContacts
from protflow.metrics.generic_metric_runner import GenericMetric
# runners
from protflow.tools.colabfold import Colabfold, calculate_poses_interaction_pae
from protflow.tools.esmfold import ESMFold
from protflow.tools.ligandmpnn import LigandMPNN
from protflow.tools.protein_edits import ChainRemover
from protflow.tools.rfdiffusion import RFdiffusion
from protflow.tools.rosetta import Rosetta
from protflow.tools.protein_edits import SequenceAdder
# plotting
from protflow.utils.plotting import violinplot_multiple_cols
# residue selection
from protflow.residues import residue_selection
#
from protflow.utils.biopython_tools import load_structure_from_pdbfile, get_sequence_from_pose


def ramp_cutoff(start_value, end_value, cycle, total_cycles) -> float:
    """
    determine filter cutoffs based on cycle number
    """

    if total_cycles == 1:
        return end_value
    step = (end_value - start_value) / (total_cycles - 1)
    return start_value + (cycle - 1) * step


def main(args):
    """
    generate de novo binders
    """

    os.makedirs(args.output_dir, exist_ok=True)

    logging.basicConfig(
        filename=os.path.join(args.output_dir, "binder_design.log"),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    hotspot_residue_selection = residue_selection(args.hotspot_residues, delim=",") # creates a ProtFlow residue selection out of a list of residues (like 'A1,A12,A24')

    # setup jobstarters (for a SLURM-based HPC)
    cpu_jobstarter = SbatchArrayJobstarter(max_cores=1000) # for CPU-demanding tasks
    small_cpu_jobstarter = SbatchArrayJobstarter(max_cores=10) # for quick calculations (like metrics)
    gpu_jobstarter = SbatchArrayJobstarter(max_cores=5, gpus=1) # for everything requiring a GPU (ESMFold, Colabfold, ...)

    # set up runners to perform protein design tasks
    rfdiffusion = RFdiffusion(jobstarter = gpu_jobstarter)
    ligandmpnn = LigandMPNN(jobstarter = gpu_jobstarter)
    esmfold = ESMFold(jobstarter = gpu_jobstarter)
    colabfold = Colabfold(jobstarter = gpu_jobstarter)
    rosetta = Rosetta(jobstarter = cpu_jobstarter, fail_on_missing_output_poses=True)
    chain_remover = ChainRemover(jobstarter = small_cpu_jobstarter)
    colabfold = Colabfold(jobstarter=gpu_jobstarter)
    seq_adder = SequenceAdder(jobstarter=small_cpu_jobstarter)

    # set up metrics to calculate scores
    contacts = LigandContacts(ligand_chain="B", min_dist=0, max_dist=10, atoms=['CA'], jobstarter=small_cpu_jobstarter) # calculates number of C-alpha atoms within 10 Angstrom of any atom that is on chain B
    tm_score_calculator = TMalign(jobstarter = small_cpu_jobstarter) # calculaes the TM score between two poses
    # the generic metric runner can run any function that takes a pose as input using a jobstarter
    rog_calculator = GenericMetric(module="protflow.utils.metrics", function="calc_rog_of_pdb", options={"chain": "A"}, jobstarter=small_cpu_jobstarter) # calculates radius of gyration for chain A
    rescontacts_calculator = GenericMetric(module="protflow.utils.metrics", function="residue_contacts", jobstarter=small_cpu_jobstarter) # calculates number of atoms/residues that are within a certain distance from a target atom or residue
    dssp = DSSP(jobstarter=small_cpu_jobstarter) # calculates secondary structure content

    # create Poses instance
    poses = Poses(poses=args.receptor_pdb, work_dir=args.output_dir, jobstarter=cpu_jobstarter) # import receptor pdb

    # add hotspot residues to poses df
    poses.df["hotspot_residues_original"] = [hotspot_residue_selection for _ in poses.poses_list()] # assign each pose the residue selection of the hotspot residues
    poses.df["hotspot_residues_postdiffusion"] = [hotspot_residue_selection for _ in poses.poses_list()] # this residue selection will be updated post-diffusion (to track changing residue numbers)

    # extract the receptor sequence
    receptor_structure = load_structure_from_pdbfile(args.receptor_pdb)
    receptor_sequence = get_sequence_from_pose(receptor_structure)
    receptor_length = len(receptor_sequence)
    contig_chains = [chain.id for chain in receptor_structure.get_chains()] # get a list of all receptor chains
    contigs = []
    for chain in contig_chains:
        resnums = [res.id[0] for res in receptor_structure[chain].get_residues()]
        contigs.append(f"{chain}{min(resnums)}-{max(resnums)}")

    # define diffusion options
    target_contig = "/0 ".join(contigs) # rfdiffusion contig of the input (receptor) chain
    print(target_contig)
    diff_opts = f"diffuser.T=50 'contigmap.contigs=[{target_contig}/0 {args.binder_length}-{args.binder_length}]' 'ppi.hotspot_res=[{args.hotspot_residues}]' inference.ckpt_override_path={args.beta_model_path}" # rfdiffusion options, same as when running rfdiffusion on the cmd line

    # run rfdiffusion
    # multiplexing (creating copies) of input poses speeds up the diffusion process, as multiple diffusion of the same pose can run in parallel
    rfdiffusion.run(poses=poses, prefix="rfdiff", num_diffusions=args.num_diffs, multiplex_poses=args.multiplex_diffs, options=diff_opts, fail_on_missing_output_poses=False, update_motifs=["hotspot_residues_postdiffusion"]) # we are updating the residue selection stored under 'hotspot_residues_postdiffusion' to track the changing residue numbers after diffusion
    hotspot_residues_postdiffusion = poses.df["hotspot_residues_postdiffusion"].iloc[0]

    # calculate rog, general contacts and hotspot contacts
    rog_calculator.run(poses=poses, prefix="rfdiff_rog") # calculate ROG
    contacts.run(poses=poses, prefix="rfdiff_contacts", normalize_by_num_atoms=False) # calculate number of contacts between chain A and B
    dssp.run(poses=poses, prefix="dssp") # determine secondary structure content
    # calculate number of contacts for each hotspot residue
    for res in hotspot_residues_postdiffusion.to_list():
        rescontact_opts={"max_distance": 12, "target_chain": "B", "partner_chain": "A", "target_resnum": int(res[1:]), "target_atom_names": ["CA"], "partner_atom_names": ["CA"]}
        rescontacts_calculator.run(poses=poses, prefix=f"hotspot_{res}_contacts", options=rescontact_opts)

    # calculate overall hotspot contacts
    poses.df["hotspot_contacts"] = sum([poses.df[f"hotspot_{res}_contacts_data"] for res in hotspot_residues_postdiffusion.to_list()]) # sum up all contacts to hotspot residues

    # make some plots of the hotspot_contacts, RFDiffusion output and the secondary structure content
    cols = ["rfdiff_plddt" , "hotspot_contacts"]
    cols = cols + [f"hotspot_{res}_contacts_data" for res in hotspot_residues_postdiffusion.to_list()] # show contacts for each individual hotspot residue
    violinplot_multiple_cols(dataframe=poses.df, cols=cols, y_labels=cols, out_path=os.path.join(poses.plots_dir, "diffusion_scores_part1.png"))

    cols = [col for col in poses.df.columns if col.startswith("dssp") and col.endswith("content")] # show content for each secondary structure element
    violinplot_multiple_cols(dataframe=poses.df, cols=cols, y_labels=cols, out_path=os.path.join(poses.plots_dir, "diffusion_scores_part2.png"))

    # filter
    poses.filter_poses_by_value(score_col="rfdiff_rog_data", value=args.rog_cutoff, operator="<=", prefix="rfdiff_rog", plot=True) # remove all poses with ROG higher than the set cutoff
    poses.filter_poses_by_value(score_col="rfdiff_contacts_contacts", value=0, operator=">", prefix="rfdiff_contacts", plot=True) # remove all poses with fewer contacts than the set cutoff
    poses.filter_poses_by_value(score_col="hotspot_contacts", value=args.hotspot_contacts_cutoff, operator=">=", prefix="rfdiff_hotspots_contacts", plot=True) # remove all poses with fewer total contacts to hotspot residues than the set cutoff
    poses.filter_poses_by_value(score_col="dssp_L_content", value = 0.25, operator="<", prefix = "L_content", plot = True) # remove all poses with more than 25% unordered (L) regions
    for res in hotspot_residues_postdiffusion.to_list():
        # remove all poses with fewer contacts than the set cutoff to any hotspot residue
        poses.filter_poses_by_value(score_col=f"hotspot_{res}_contacts_data", value=args.per_hotspot_contacts_cutoff, operator=">=", prefix=f"rfdiff_{res}_hotspot_contacts", plot=True)

    # calculate a composite score that combines ROG, hotspot contacts, unordered content,
    # the hotspot contacts are deemed more essential and therefore have an increased weight (-2)
    # the sign (+ or -) of weights depends on if higher or lower numbers are beneficial for the composite score
    # we want to have a low ROG and unordered content (weights +1, respectively) and high number of contacts (weight -2)

   # calculate composite score
    diffusion_comp_score_scoreterms = ["rfdiff_rog_data", "hotspot_contacts", "dssp_L_content"]
    diffusion_comp_score_weights = [1, -2, 1]
    poses.calculate_composite_score(name="diffusion_comp_score", scoreterms=diffusion_comp_score_scoreterms, weights=diffusion_comp_score_weights, plot=True)

    # filter for the top poses
    poses.filter_poses_by_rank(score_col="diffusion_comp_score", n=args.num_opt_input_poses, prefix="diffusion_comp_score", plot=True, plot_cols=diffusion_comp_score_scoreterms)


    # dump output poses
    results_dir = os.path.join(poses.work_dir, "diffusion_results")
    os.makedirs(results_dir, exist_ok=True)
    poses.save_poses(results_dir)

    if args.skip_optimization:
        sys.exit(1) # skip optimization if set

    ########################################################## OPTIMIZATION ##########################################################

    # run optimization iteratively
    for cycle in range(1, args.opt_cycles + 1):
        logging.info(f"Starting cycle number {cycle}")

        # thread a sequence on binders
        if cycle == 1:
            # after diffusion, the receptor chain is chain B
            # all residues on the receptor chain should not be designable, so we define them as fixed residues during LigandMPNN
            fixed_residues = ' '.join([f'B{i}' for i in range(1+args.binder_length, receptor_length + 1 + args.binder_length)]) # rfdiffusion outputs continous residue numbers over chains
            mpnn_opts = f"--fixed_residues {fixed_residues}"
            logging.info(f"Cycle number {cycle}: the fixed residues for LigandMPNN are: {fixed_residues}")
        else:
            fixed_residues = ' '.join([f'B{i}' for i in range(1, receptor_length + 1)]) # colabfold outputs separate residue numbers for each chain
            mpnn_opts = f"--fixed_residues {fixed_residues}"
            logging.info(f"Cycle number {cycle}: the fixed residues for LigandMPNN are: {fixed_residues}")

        # we create 5 sequenes per pose, and return the PDBs with the sequences threaded on the structures instead of the .fasta files
        # the receptor chain residues are kept fixed (mpnn_opts)
        ligandmpnn.run(poses=poses, prefix=f"cycle_{cycle}_seq_thread", nseq=5, model_type="soluble_mpnn", options=mpnn_opts, return_seq_threaded_pdbs_as_pose=True)

        # relax poses
        fr_options = f"-parser:protocol {args.relax_protocol} -beta" # define options for rosetta relax runs (beta weights, and path to relax xml)
        rosetta.run(poses=poses, prefix=f"cycle_{cycle}_rlx", nstruct=3, options=fr_options, rosetta_application="rosetta_scripts.default.linuxgccrelease") # 3 relax trajectories per pose
        logging.info(f"Cycle number {cycle}: relaxing poses complete")

        # calculate composite score containing surface aggregation propensity, total score, interaction energy between binder and receptor, and shape complementarity (all defined in Rosetta relax xml)
        poses.calculate_composite_score(
            name=f"cycle_{cycle}_rlx_comp_score",
            scoreterms=[
                f"cycle_{cycle}_rlx_sap_score",
                f"cycle_{cycle}_rlx_total_score",
                f"cycle_{cycle}_rlx_interaction_score_interaction_energy",
                ],
            weights =  [1, 2, 2],
            plot=True)

        # filter to top sequence per optimization input backbone
        poses.filter_poses_by_rank(n=1, score_col=f"cycle_{cycle}_rlx_comp_score", group_col="rfdiff_location" if cycle == 1 else f"cycle_{cycle - 1}_reindex_location")

        # generate sequences for relaxed poses
        ligandmpnn.run(poses=poses, prefix=f"cycle_{cycle}_mpnn", nseq=30, model_type="soluble_mpnn", options=mpnn_opts, return_seq_threaded_pdbs_as_pose=True)
        logging.info(f"Cycle number {cycle}: LigandMPNN for relaxed poses complete.")

        # remove target chain
        chain_remover.run(poses=poses, prefix=f"cycle_{cycle}_rm_target", chains=["B"])

        # write .fasta files without target
        poses.convert_pdb_to_fasta(prefix=f"cycle_{cycle}_fasta", update_poses=True)

        # predict sequences with ESMFOLD
        esmfold.run(poses=poses, prefix=f"cycle_{cycle}_esm")
        logging.info(f"Cycle number {cycle}: ESM prediction complete")

        # filter for predictions with high confidence (increase cutoff each cycle)
        esm_plddt_cutoff = ramp_cutoff(args.opt_plddt_cutoff_start, args.opt_plddt_cutoff_end, cycle, args.opt_cycles)
        poses.filter_poses_by_value(score_col=f"cycle_{cycle}_esm_plddt", value=esm_plddt_cutoff, operator=">", prefix=f"cycle_{cycle}_esm_plddt", plot=True)

        # calculate tm score between prediction and relaxed pose
        tm_score_calculator.run(poses=poses, prefix=f"cycle_{cycle}_tm", ref_col=f"cycle_{cycle}_rlx_location")

        # remove predictions that don't look like relaxed pose
        poses.filter_poses_by_value(score_col=f"cycle_{cycle}_tm_TM_score_ref", value=0.9, operator=">", prefix=f"cycle_{cycle}_tm_score", plot=True)

        # calculate composite score
        esm_comp_scoreterms = [f"cycle_{cycle}_tm_TM_score_ref", f"cycle_{cycle}_esm_plddt"]
        esm_comp_weights = [-1,-2]
        poses.calculate_composite_score(name=f"cycle_{cycle}_esm_composite_score", scoreterms=esm_comp_scoreterms, weights=esm_comp_weights, plot=True)

        # filter to cycle input poses (max 10 poses)
        poses.filter_poses_by_rank(n=10, score_col=f"cycle_{cycle}_esm_composite_score", group_col="rfdiff_location" if cycle == 1 else f"cycle_{cycle - 1}_reindex_location", prefix=f"cycle_{cycle}_esm_comp_per_bb", plot=True, plot_cols=esm_comp_scoreterms)

        # filter for maximum number of input poses for colabfold
        poses.filter_poses_by_rank(n=200, score_col=f"cycle_{cycle}_esm_composite_score", prefix=f"cycle_{cycle}_esm_comp", plot=True, plot_cols=esm_comp_scoreterms)

        # add the complete receptor sequence to the fasta file:
        poses.convert_pdb_to_fasta(prefix=f"cycle_{cycle}_complex_fasta", update_poses=True)

        # add target sequence
        seq_adder.run(poses=poses, prefix=f"cycle_{cycle}_target_seq", sequence=receptor_sequence, insert_idx=-1) # add chain at last position

        # predict complexes with ColabFold
        colabfold_opts = "--num-models 3 --num-recycle 3"
        colabfold.run(poses=poses, prefix=f"cycle_{cycle}_af2", options=colabfold_opts)
        logging.info(f"Cycle number {cycle}: Colabfold complete")

        # filter for predictions with high confidence
        af2_plddt_cutoff = ramp_cutoff(args.opt_plddt_cutoff_start, args.opt_plddt_cutoff_end, cycle, args.opt_cycles)
        poses.filter_poses_by_value(score_col=f"cycle_{cycle}_af2_plddt", value=af2_plddt_cutoff, operator=">", prefix=f"cycle_{cycle}_af2_plddt", plot=True)

        # calculate the TM score of colabfold predictions to relaxed poses:
        tm_score_calculator.run(poses=poses, prefix=f"cycle_{cycle}_af2_tm", ref_col=f"cycle_{cycle}_rlx_location")

        # filter for TM score
        poses.filter_poses_by_value(score_col=f"cycle_{cycle}_af2_tm_TM_score_ref", value=0.9, operator=">", prefix=f"cycle_{cycle}_af2_tm_score", plot=True)

        ## to confirm that the binder is at the correct target position check the hotspot contacts:
        # calculate general contacts and hotspot contacts
        tmp = []
        for res in hotspot_residue_selection.to_list():
            chain, resnum = [res[0], res[1:]]
            tmp.append([chain, resnum])
            rescontact_opts={"max_distance": 12, "target_chain": chain, "partner_chain": "A", "target_resnum": resnum, "target_atom_names": ["CA"], "partner_atom_names": ["CA"]}
            rescontacts_calculator.run(poses=poses, prefix=f"cycle_{cycle}_hotspot_{chain}{resnum}_contacts", options=rescontact_opts)

        logging.info(f"Cycle number {cycle}: the hotspot contacts are {tmp}")

        # calculate overall hotspot contacts
        poses.df[f"cycle_{cycle}_hotspot_contacts"] = sum([poses.df[f"cycle_{cycle}_hotspot_{res}_contacts_data"] for res in hotspot_residue_selection.to_list()])

        # filter out all poses where the contact between target and binder is below the cutoff
        poses.filter_poses_by_value(score_col=f"cycle_{cycle}_hotspot_contacts", value=args.hotspot_contacts_cutoff, operator=">", prefix=f"cycle_{cycle}_hotspots_contacts", plot=True)

        # calculate the PAE interaction:
        calculate_poses_interaction_pae(
            poses=poses,
            prefix=f"cycle_{cycle}",
            pae_list_col=f"cycle_{cycle}_af2_pae_list",
            binder_start=0,
            binder_end=args.binder_length - 1,
            target_start=args.binder_length,
            target_end=receptor_length)

        # calculate a composite score of colabfold metrics:
        colabfold_comp_cols = [
                f"cycle_{cycle}_hotspot_contacts",
                f"cycle_{cycle}_af2_tm_TM_score_ref",
                f"cycle_{cycle}_af2_plddt",
                f"cycle_{cycle}_af2_iptm",
                f"cycle_{cycle}_pae_interaction"]
        colabfold_comp_weigths = [-1, -1, -2, -3, 4]
        poses.calculate_composite_score(
            name = f"cycle_{cycle}_opt_composite_score",
            scoreterms = colabfold_comp_cols,
            weights = colabfold_comp_weigths,
            plot = True
        )

        #filter the poses:
        poses.filter_poses_by_rank(
            n = 5, # output poses per unique rfdiffusion backbone
            score_col = f"cycle_{cycle}_opt_composite_score",
            prefix = f"cycle_{cycle}_opt_composite_score",
            plot = True,
            plot_cols=[
                f"cycle_{cycle}_hotspot_contacts",
                f"cycle_{cycle}_af2_tm_TM_score_ref",
                f"cycle_{cycle}_af2_plddt",
                f"cycle_{cycle}_af2_iptm",
                f"cycle_{cycle}_pae_interaction"
            ],
            group_col = "rfdiff_location"
        )

        poses.df = poses.df.sort_values(f"cycle_{cycle}_opt_composite_score")
        poses.reindex_poses(prefix=f"cycle_{cycle}_reindex", force_reindex=True, group_col="rfdiff_location") # reset the number of index layers
        poses.df[f"cycle_{cycle}_reindex_location"] = poses.df["poses"]

        # for checking the ouput
        poses.save_poses(os.path.join(poses.work_dir, f"cycle_{cycle}_output"))
        poses.save_scores(os.path.join(poses.work_dir, f"cycle_{cycle}_scores.json"))


    # relax all optimized structures & calculate interaction area & delta scores
    fr_options = f"-parser:protocol {args.relax_protocol} -beta"
    rosetta.run(poses=poses, prefix="final_rlx", nstruct=3, options=fr_options, rosetta_application="rosetta_scripts.default.linuxgccrelease")
    logging.info(f"After all {cycle} cycles are completed final relaxing poses is complete")

    # filter for pose with lowest total score for each pose
    poses.filter_poses_by_rank(
        n = 1,
        score_col = "final_rlx_total_score",
        prefix = "final_rlx_total_score",
        plot = True,
        remove_layers = 1 # subtract one index layer then group, same result as group_col="final_rlx_location"
    )

    # calculate a final composite score:
    final_comp_cols = colabfold_comp_cols + ["final_rlx_sap_score",  "final_rlx_total_score", "final_rlx_interaction_score_interaction_energy"]
    final_comp_weights = colabfold_comp_weigths + [1, 1, 1]
    poses.calculate_composite_score(name="final_comp_score", scoreterms=final_comp_cols, weights = final_comp_weights, plot=True)

    # filter for the final top 20 poses
    poses.filter_poses_by_rank(
        n = 20,
        score_col = "final_comp_score",
        prefix = "final_comp_score",
        plot = True,
        plot_cols=final_comp_cols,
    )

    poses.save_poses(results := os.path.join(poses.work_dir, "results"))
    violinplot_multiple_cols(dataframe=poses.df, cols=final_comp_cols, y_labels=final_comp_cols, out_path=os.path.join(results, "scores.png"))

if __name__ == "__main__":
    import argparse
    # mandatory
    argparser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    argparser.add_argument("--receptor_pdb", type=str, required=True, help="Path to receptor pdb.")
    argparser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    argparser.add_argument("--hotspot_residues", type=str, required=True, help="Hotspot residues on the target separated by ',' (e.g. 'B18,B39,B41,B108,B131')")
    argparser.add_argument("--relax_protocol", type=str, required=True, help="Path to Rosetta xml used for relaxing poses.")
    argparser.add_argument("--beta_model_path", type=str, required=True, help="Path to RFdiffusion beta model.")

    # filters
    argparser.add_argument("--per_hotspot_contacts_cutoff", type=int, default=0, help="Minimum number of contacts for each hotspot residue")
    argparser.add_argument("--rog_cutoff", type=float, default=18, help="Cutoff for radius of gyration post-diffusion.")
    argparser.add_argument("--hotspot_contacts_cutoff", type=int, default=20, help="Minimum total number of contacts for all hotspot residues")

    # general optionals
    argparser.add_argument("--skip_optimization", action="store_true", help="Skip the iterative optimization.")
    argparser.add_argument("--num_diffs", type=int, default=5, help="Number of RFdiffusions.")
    argparser.add_argument("--multiplex_diffs", type=int, default=100, help="Number of copies that should be generated of input structure before diffusion.")
    argparser.add_argument("--binder_length", type=int, default=80, help="Starting amino acid of the binder.")
    argparser.add_argument("--num_opt_input_poses", type=int, default=100, help="The number of input poses optimized")

    # optimization optionals
    argparser.add_argument("--opt_cycles", type=int, default=3, help="The number of optimization cycles performed.")
    argparser.add_argument("--opt_plddt_cutoff_end", type=float, default=85, help="End value for plddt filter after each optimization cycle. Filter will be ramped from start to end during optimization.")
    argparser.add_argument("--opt_plddt_cutoff_start", type=float, default=70, help="Start value for plddt filter after each optimization cycle. Filter will be ramped from start to end during optimization.")
    arguments = argparser.parse_args()
    main(arguments)

#/home/tripp/RFdiffusion/models/Complex_beta_ckpt.pt
