%% LST-LGA segmentation

function LST(path)

addpath('/home/tesla-gpu/Documenti/spm12/')
addpath('/home/tesla-gpu/Scaricati/NIFTI/')

T1_img = [path, 'lst/T1.nii'];
FLAIR_img = [path, 'lst/FLAIR.nii'];

matlabbatch{1}.spm.tools.LST.lga.data_T1 = {T1_img};
matlabbatch{1}.spm.tools.LST.lga.data_F2 = {FLAIR_img};
matlabbatch{1}.spm.tools.LST.lga.opts_lga.initial = 0.05;
matlabbatch{1}.spm.tools.LST.lga.opts_lga.mrf = 1;
matlabbatch{1}.spm.tools.LST.lga.opts_lga.maxiter = 50;
matlabbatch{1}.spm.tools.LST.lga.html_report = 0;

spm_jobman('run', matlabbatch)
clear matlabbatch

LST_img = [path,'lst/ples_lga_0.05_rmFLAIR.nii'];
LST_vol = load_untouch_nii(LST_img).img;

if sum(LST_vol(:)) > 0
    
    matlabbatch{1}.spm.spatial.coreg.estwrite.ref = {FLAIR_img};
    matlabbatch{1}.spm.spatial.coreg.estwrite.source = {T1_img};
    matlabbatch{1}.spm.spatial.coreg.estwrite.other = {LST_img};
    matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.cost_fun = 'nmi';
    matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.sep = [4 2];
    matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.tol = [0.02 0.02 0.02 0.001 0.001 0.001 0.01 0.01 0.01 0.001 0.001 0.001];
    matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.fwhm = [7 7];
    matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.interp = 0;
    matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.wrap = [0 0 0];
    matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.mask = 0;
    matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.prefix = 'r';
    
    spm_jobman('run', matlabbatch)
    clear matlabbatch
    
end

end