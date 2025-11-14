from os import makedirs, system, remove
from os.path import isdir
import numpy as np
from shutil import copy2, move, rmtree
from configparser import ConfigParser
from nipype.interfaces.ants import N4BiasFieldCorrection
from nipype.interfaces.fsl import FLIRT, ConvertXFM, FIRST
from nipype.interfaces.fsl.utils import ImageMaths
from nipype.interfaces.freesurfer.preprocess import MRIConvert
import nibabel as nib
from scipy.ndimage import label, rotate
import fill_voids
from glob import glob
from fpdf import FPDF
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd


class LesionScan:


    def run_samseg(self, path):
        T1 = 'T1_to_FLAIR.nii.gz'
        FLAIR = 'FLAIR.nii.gz'

        system('run_samseg --input ' + path + T1 + ' ' + path + FLAIR + ' --lesion --lesion-mask-pattern 0 1 '
                                                                        '--pallidum-separate --output ' + path + 'samseg/samsegOutput')

        mc = MRIConvert()
        mc.inputs.in_file = path + 'samseg/samsegOutput/seg.mgz'
        mc.inputs.out_file = path + 'samseg/seg.nii.gz'
        mc.inputs.out_type = 'niigz'
        mc.run()

        maths = ImageMaths()
        maths.inputs.in_file = path + 'samseg/seg.nii.gz'
        maths.inputs.op_string = '-thr 99 -uthr 99 -bin'
        maths.inputs.out_file = path + 'samseg/lesion_samseg.nii.gz'
        maths.run()

    def run_lst(self, path):
        cmd = 'gunzip %slst/*.nii.gz'
        system(cmd)
        cmd = 'matlab -nodisplay -r \"LST(\'%s\'); exit\"'
        system(cmd)

    def run_nicms(self, nicms_path, path):
        config = ConfigParser()
        config.read(nicms_path + 'config/configuration.cfg')
        config.set('database', 'inference_folder', path + 'nicms')
        config.set('database', 'flair_tags', 'FLAIR_bfc')
        config.set('database', 't1_tags', 'T1_to_FLAIR_bfc')
        with open(nicms_path + 'config/configuration.cfg', 'w') as configfile:
            config.write(configfile)

        python_interpreter = '/home/tesla-gpu/anaconda3/envs/nicms/bin/python'
        system(python_interpreter + ' ' + nicms_path + 'nic_infer_segmentation_batch.py')

    def run_unet(self, unet_path, path):

        config = ConfigParser()
        config.read(unet_path + 'Configuration_file/config_network.ini')
        config.set('MP2RAGE_inference', 'path_to_search', path + 'unet/MP2RAGE/')
        config.set('FLAIR_inference', 'path_to_search', path + 'unet/FLAIR/')
        config.set('INFERENCE', 'save_seg_dir', path + 'unet/inference/')
        config.set('INFERENCE', 'path_to_search', path + 'unet/inference/')
        with open(unet_path + 'Configuration_file/config_network.ini', 'w') as configfile:
            config.write(configfile)

        python_interpreter = '/home/tesla-gpu/anaconda3/envs/larosa/bin/python'
        system(python_interpreter + ' ' + unet_path + 'NiftyNet/net_run.py inference -c ' + unet_path +
               'Configuration_file/config_network.ini -a niftynet.application.segmentation_application.SegmentationApplication')

    def run_truenet(self, truenet_path, path):
        cmd = 'prepare_truenet_data --FLAIR=' + path + 'truenet/FLAIR.nii.gz --T1=' + path + 'truenet/T1.nii.gz ' +\
              '--outname=' + path + 'truenet/MS --masterfile=' + path + 'master.txt --nodistmaps -v'
        system(cmd)
        cmd = 'echo FLAIR T1 >> ' + path + 'truenet/masterfile.txt'
        system(cmd)
        cmd = 'echo ' + path + 'truenet/MS_FLAIR_brain_restore.nii.gz ' + path + 'truenet/MS_T1_brain_2FLAIR.nii.gz ' +\
              '>> ' + path + 'truenet/masterfile.txt'
        system(cmd)
        cmd = 'export TRUENET_PRETRAINED_MODEL_PATH=' + truenet_path + '; truenet apply -i ' + path +\
              'truenet/masterfile.txt -m mwsc -o ' + path + 'truenet'
        system(cmd)

    def organize_results(self, path):
        copy2(path + 'samseg/lesion_samseg.nii.gz', path + 'lesion_samseg.nii.gz')
        copy2(path + 'lst/rples_lga_0.05_rmFLAIR.nii', path + 'lesion_lst.nii')
        copy2(path + 'nicms/subject/baseline_2ch/baseline_2ch_hard_seg_FLAIR.nii.gz', path + 'lesion_nicms.nii.gz')
        copy2(path + 'unet/inference/nifty_output.nii.gz', path + 'lesion_nifty.nii.gz')
        copy2(path + 'truenet/Predicted_probmap_truenet_MS_T1_brain_2FLAIR.nii.gz', path + 'lesion_truenet.nii.gz')

    def build_consensus_mask(self, path):
        flair = nib.load(path + 'FLAIR.nii.gz')
        dims = flair.header['pixdim']

        samseg = nib.load(path + 'lesion_samseg.nii.gz').get_fdata()

        lst = nib.load(path + 'lesion_lst.nii').get_fdata()

        nicms = nib.load(path + 'lesion_nicms.nii.gz').get_fdata()

        nifty = nib.load(path + 'lesion_nifty.nii.gz').get_fdata()
        nifty[np.where(np.isnan(nifty))] = 1

        truenet = nib.load(path + 'lesion_truenet.nii.gz').get_fdata()

        voting = samseg + lst + nicms + nifty + truenet
        voting[voting < 3] = 0
        voting[voting >= 3] = 1
        mask_lab = label(voting)[0]
        for lab in range(1, len(np.unique(mask_lab))):
            lesion_voxels = np.sum((mask_lab == lab).astype(int))
            if lesion_voxels <= 7:
                voting[mask_lab == lab] = 0

        nslices = voting.shape[2]
        for slice in range(0, nslices):
            voting[:, :, slice] = fill_voids.fill(voting[:, :, slice], in_place=False)

        number_lesion = label(voting)[1]
        lesion_load = (dims[1] * dims[2] * dims[3] * np.sum(voting) / 1000)

        img = nib.Nifti1Image(voting, affine=flair.affine)
        nib.save(img, path + 'lesion_consensus.nii.gz')

        return number_lesion, lesion_load


def main():
    
    path = '/home/tesla-gpu/Documenti/MS_lesion_project_v2/LesionScan_Sim2/'

    consensus_seg = LesionScan()

    consensus_seg.run_samseg(path)
    consensus_seg.run_lst(path)
    consensus_seg.run_nicms('/home/tesla-gpu/Scaricati/nicMSlesions/', path)
    consensus_seg.run_unet('/home/tesla-gpu/Scaricati/MS-lesion-segmentation/', path)
    consensus_seg.run_truenet('/home/tesla-gpu/Scaricati/MWSC_FLAIR_T1/', path)

    consensus_seg.organize_results(path)

    number_lesion, lesion_load = consensus_seg.build_consensus_mask(path)


if __name__ == "__main__":

    main()
