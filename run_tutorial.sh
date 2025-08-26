#!/bin/sh

python hotspot_binder_design_tutorial.py --receptor_pdb input/egfr_cetuxi.pdb --output_dir tutorial --hotspot_residues 'B18,B39,B41,B108,B131' --beta_model_path '/path/to/RFdiffusion/models/Complex_beta_ckpt.pt' --relax_protocol 'fastrelax_interaction.xml'
