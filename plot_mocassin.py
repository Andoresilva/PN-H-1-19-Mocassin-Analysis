import numpy as np
import matplotlib.pyplot as plt
import sys, os
import pandas as pd

from mocassin_tools import *

from matplotlib.colors import LogNorm
from astropy.io import fits
from astropy import units as u
from astropy import wcs
from astropy.table import unique
from astropy.visualization import make_lupton_rgb
import scipy.ndimage as ndimage
from scipy.signal import savgol_filter, medfilt
import warnings
warnings.filterwarnings('ignore')

plt.close('all')

############################################################
# define model directory

# MOCASSIN run directory (must contain input/ and output/ with the full grid files)
model_dir = 'model/'
fig_dir = 'results/figs/'
map_dir = 'results/maps/'


mod_id = model_dir.split(sep='/')[-2]

############################################################
# Check the existence of important directories for output

if not os.path.exists(fig_dir):
    os.makedirs(fig_dir)
    print(f"Diretório '{fig_dir}' criado com sucesso!")
else:
    print(f"O diretório '{fig_dir}' já existe.")
    
if not os.path.exists(map_dir):
    os.makedirs(map_dir)
    print(f"Diretório '{map_dir}' criado com sucesso!")
else:
    print(f"O diretório '{map_dir}' já existe.")
    
############################################################
# Read input file from mocassin

print ('Reading in input parameters from input.in ...')
moc_in = open(model_dir+"input/input.in", "r")
lines = moc_in.readlines()
moc_pars = []
for line in lines:
    if (line.split() != []):
        moc_pars.append(line.split())
moc_in.close()    

if ['symmetricXYZ'] in moc_pars: 
    do_x8 = True
else:
    do_x8 = False
# define inclination angle
#incl_angle = [55.,10.,0.]
incl_angle = [0.,0.,0.]

############################################################
# Reading Grid Structure
        
print ('Reading Grid Structure ...')
grid0 = open(model_dir+"output/grid0.out", "r")
lines = grid0.readlines()

nx,ny,nz, aux = [int(x) for x in (lines[1].split())[0:4]]
ncell = nx*ny*nz

aux,Rout = [float(x) for x in (lines[1].split())[4:]]
X = np.array([float(x) for x in lines[2:2+nx]])
Y = np.array([float(x) for x in lines[2+nx:2+nx+ny]])
Z = np.array([float(x) for x in lines[2+nx+ny:2+nx+ny+nz]])

XX, YY, ZZ = np.meshgrid(X,Y,Z, indexing='ij')

aux = np.array([[int(y) for y in x.split()] for x in lines[2+nx+ny+nz:]])
converged = np.reshape(aux[:,1],(nx,ny,nz))

plt.figure()
plt.imshow(converged[:,:,int(nx/2)])
plt.title('Cell convergente')

if (nx == ny == nz or Rout == 0):
    Rout = np.abs(Z).max() 

############################################################
# reading  electron temperatures, electron densities and hydrogen densities

print ('Reading Ne and Te Structure ...')
grid1 = np.loadtxt(model_dir+'output/grid1.out')

Te = np.reshape(grid1[:,0],(nx,ny,nz))
Ne = np.reshape(grid1[:,1],(nx,ny,nz))
H0 = np.reshape(grid1[:,2],(nx,ny,nz))

if do_x8:
    Te = cube_rot(make_cube(Te),incl_angle[0],incl_angle[1],incl_angle[2],order=1)
    Ne = cube_rot(make_cube(Ne),incl_angle[0],incl_angle[1],incl_angle[2],order=1)
    H0 = cube_rot(make_cube(H0),incl_angle[0],incl_angle[1],incl_angle[2],order=1)
else:
    Te = cube_rot(Te,incl_angle[0],incl_angle[1],incl_angle[2],order=1)
    Ne = cube_rot(Ne,incl_angle[0],incl_angle[1],incl_angle[2],order=1)
    H0 = cube_rot(H0,incl_angle[0],incl_angle[1],incl_angle[2],order=1)


print('Peak density in H0: ',H0.max())

# f,ax = plt.subplots(1,3,figsize=(11,3))
# p1 = ax[0].imshow(H0.sum(axis=0), origin='upper')
# f.colorbar(p1, ax=ax[0])
# ax[0].set_title('H density ($cm^{-3}$)', fontsize=15)
# ax[0].axis('off')
# p2 = ax[1].imshow(Ne.sum(axis=0), origin='upper')
# f.colorbar(p2, ax=ax[1])
# ax[1].set_title('Ne ($cm^{-3}$)', fontsize=15)
# ax[1].axis('off')
# p3 = ax[2].imshow(Te.sum(axis=0), origin='upper')
# f.colorbar(p3, ax=ax[2])
# ax[2].set_title('Te (K)', fontsize=15)
# ax[2].axis('off')
# plt.tight_layout()
# plt.tick_params(axis='both', which='major', labelsize=15)
# plt.savefig(fig_dir+'projected_H0_Ne_Te_mod.png', dpi=300)




# mesmo de cima mas com tamanho de texto ajustado

f, ax = plt.subplots(1, 3, figsize=(11, 3))

# Painel 1
p1 = ax[0].imshow(H0.mean(axis=0), origin='upper')
cb1 = f.colorbar(p1, ax=ax[0])
cb1.ax.tick_params(labelsize=12) # Ajuste o tamanho da fonte do colorbar aqui
ax[0].set_title('H density ($cm^{-3}$)', fontsize=15)
ax[0].axis('off')

# Painel 2
p2 = ax[1].imshow(Ne.mean(axis=0), origin='upper')
cb2 = f.colorbar(p2, ax=ax[1])
cb2.ax.tick_params(labelsize=12) # Ajuste o tamanho da fonte do colorbar aqui
ax[1].set_title('Ne ($cm^{-3}$)', fontsize=15)
ax[1].axis('off')

# Painel 3
p3 = ax[2].imshow(Te.mean(axis=0), origin='upper')
cb3 = f.colorbar(p3, ax=ax[2])
cb3.ax.tick_params(labelsize=12) # Ajuste o tamanho da fonte do colorbar aqui
ax[2].set_title('Te (K)', fontsize=15)
ax[2].axis('off')

plt.tight_layout()
plt.savefig(fig_dir+'projected_H0_Ne_Te_mod.png', dpi=300)


#==================


ind_cut = H0.shape[0]//2
    
f,ax = plt.subplots(1,3,figsize=(11,3))
p1 = ax[0].imshow(H0[ind_cut,:,:], origin='upper',norm=LogNorm(vmin=500))
f.colorbar(p1, ax=ax[0])
ax[0].set_title('H density ($cm^{-3}$)', fontsize=15)
ax[0].axis('off')
p2 = ax[1].imshow(Ne[ind_cut,:,:], origin='upper',norm=LogNorm(vmin=500))
f.colorbar(p2, ax=ax[1])
#ax[1].contour(H0,colors='w')
ax[1].set_title('Ne ($cm^{-3}$)', fontsize=15)
ax[1].axis('off')
p3 = ax[2].imshow(Te[ind_cut,:,:], origin='upper',norm=LogNorm(vmin=8000))
f.colorbar(p3, ax=ax[2])
ax[2].set_title('Te (K)', fontsize=15)
ax[2].axis('off')
plt.tight_layout()
plt.tick_params(axis='both', which='major', labelsize=15)
plt.savefig(fig_dir+'Zcut_H0_Ne_Te_mod.png', dpi=300)


# mesmo de cima mas com tamanho de texto ajustado

from matplotlib.colors import LogNorm # Certifique-se de que este import está no seu código

f, ax = plt.subplots(1, 3, figsize=(11, 3))

# Painel 1
p1 = ax[0].imshow(H0[ind_cut,:,:], origin='upper', norm=LogNorm(vmin=500))
cb1 = f.colorbar(p1, ax=ax[0])
cb1.ax.tick_params(labelsize=12) # Ajuste da fonte do colorbar
ax[0].set_title('H density ($cm^{-3}$)', fontsize=15)
ax[0].axis('off')

# Painel 2
p2 = ax[1].imshow(Ne[ind_cut,:,:], origin='upper', norm=LogNorm(vmin=500))
cb2 = f.colorbar(p2, ax=ax[1])
cb2.ax.tick_params(labelsize=12) # Ajuste da fonte do colorbar
ax[1].set_title('Ne ($cm^{-3}$)', fontsize=15)
ax[1].axis('off')

# Painel 3
p3 = ax[2].imshow(Te[ind_cut,:,:], origin='upper', norm=LogNorm(vmin=8000))
cb3 = f.colorbar(p3, ax=ax[2])
cb3.ax.tick_params(labelsize=12) # Ajuste da fonte do colorbar
ax[2].set_title('Te (K)', fontsize=15)
ax[2].axis('off')

plt.tight_layout()
# O comando plt.tick_params abaixo não afeta os colorbars, 
# mas pode ser mantido se você tiver eixos ativos em outros plots.
plt.savefig(fig_dir+'Zcut_H0_Ne_Te_mod.png', dpi=300)

############################################################
# Read input file from mocassin

print ('Reading in lineflux.out file ...')
lineflux = open(model_dir+"output/lineFlux.out", "r")
lines = lineflux.readlines()
line_flux_out = []
for line in lines:
    if (line.split() != []):
        line_flux_out.append(line.split())
lineflux.close()    

hbeta = float(line_flux_out[2][3])


############################################################
# Other data needed
dist = 9000.   # adopted distance of the Final model (dissertation, Sec. 5.3)

mod_hbeta = (hbeta*1.e36)/4./np.pi/(3.086e18*dist)**2
print ('Using distance of d =%5.0f parsecs.'%dist)
print ('Model Hbeta at earth: %6.2e   Lit.: 1.2e-11 '%mod_hbeta)
 
############################################################
# observed size for given distance
arcsec_sz = 3600.*180./np.pi*np.arctan(Rout/(dist*3.086e18))

# determine arcsec per cell
arcsec_cell = arcsec_sz/(nz/2)


############################################################
# reading  line emissivities
#%%


print ('Reading line emissivities ...')
lines = np.loadtxt(model_dir+'input/plot.in', skiprows=1, usecols=2)
emiss = np.loadtxt(model_dir+'output/plot.out')

# generate line maps  and save fits files
plot_lines = [4861., 5008., 6585., 4686., 6718.,1906.]

cont = 1
line_maps = []

for i in range(len(lines)):
#    print ('Doing line %5.0f '%lines[i], i)
    cube = np.reshape(emiss[:,i+1],(nx,ny,nz))
    if do_x8:
        # correct for escaped border photons in symmetricXYZ mode 
        cube[0,:,:] = cube[0,:,:] * 2
        cube[:,0,:] = cube[:,0,:] * 2
        cube[:,:,0] = cube[:,:,0] * 2
        cube[-1,:,:] = cube[-1,:,:] * 2
        cube[:,-1,:] = cube[:,-1,:] * 2
        cube[:,:,-1] = cube[:,:,-1] * 2
        cube = make_cube(cube)
        cube = cube_rot(cube,incl_angle[0],incl_angle[1],incl_angle[2],order=1)
    else:
        cube = cube_rot(cube,incl_angle[0],incl_angle[1],incl_angle[2],order=1)
        


    if(lines[i] == 6563.):
        hacube = cube
    if(lines[i] == 4861.):
        hbcube = cube
    if(lines[i] == 6585.):
        n26583cube = cube
    if(lines[i] == 5756.):
        n25756cube = cube
    if(lines[i] == 9072.):
        s39072cube = cube
    if(lines[i] == 4364.):
        o34363cube = cube
    if(lines[i] == 6302.):
        o16300cube = cube
    line_maps.append(np.nansum(cube,axis=0))

    hdu = fits.PrimaryHDU(np.flip(np.nansum(cube,axis=0),axis=0)*1.e36)
    hdulist = fits.HDUList([hdu])
        
    hdulist[0].header['Lambda'] = str(lines[i])
    hdulist[0].header['CTYPE1'] = 'RA---TAN'
    hdulist[0].header['CTYPE2'] = 'DEC--TAN'
    hdulist[0].header['CDELT1'] = -(arcsec_cell*u.arcsec).to(u.degree).value 
    hdulist[0].header['CDELT2'] = (arcsec_cell*u.arcsec).to(u.degree).value
    hdulist[0].header['CUNIT1'] = 'deg'
    hdulist[0].header['CUNIT2'] = 'deg'
    
    hdulist[0].header['CRVAL1'] =   262.51065          
    hdulist[0].header['CRVAL2'] =   -27.98836 

    # hdulist[0].header['CRVAL1'] =   262.5106413854838  + (-0.77* u.arcsec).to(u.degree).value                    
    # hdulist[0].header['CRVAL2'] =   -27.9883641434318 + (0.75* u.arcsec).to(u.degree).value            
           
    if do_x8:
        hdulist[0].header['CRPIX1'] = int(nz)+1
        hdulist[0].header['CRPIX2'] = int(nx)+1
    else:
        hdulist[0].header['CRPIX1'] = int(nz/2)+1
        hdulist[0].header['CRPIX2'] = int(nx/2)+1
        
    
    hdulist.writeto(map_dir+mod_id+'_model_'+str(incl_angle)+'_'+str(lines[i])+'.fits',overwrite=True, output_verify='fix')


###############################################################################
# Plot line maps
plot_lines = [4861., 5008., 6585., 4686., 6718.,5877.]

plt.figure()
cont = 1
for line in plot_lines:
    ax = plt.subplot(2,3,cont)
    ind = np.where(lines == line)
    ax.imshow((line_maps[ind[0][0]]+1.0e-16)/line_maps[ind[0][0]].max(),norm=LogNorm(vmin=1.e-6,vmax=0.99), origin='lower')
    ax.axis('off')
    #ax.imshow((line_maps[ind[0][0]]+1.0e-16)/line_maps[ind[0][0]].max(), vmin=1.e-8,vmax=0.6)
    ax.set_title(str(line))
    cont += 1
    plt.gca().invert_yaxis()
plt.tight_layout()
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(fig_dir+'model_linemaps-log.png', dpi=300)


plt.figure(figsize=(10,6))
cont = 1
for line in plot_lines:
    ax = plt.subplot(2,3,cont)
    ind = np.where(lines == line)
    ax.axis('off')
    ax.imshow((line_maps[ind[0][0]]+1.0e-16)/line_maps[ind[0][0]].max(), vmin=1e-6,vmax=0.99, origin='lower')
    ax.set_title(str(line))
    cont += 1
    plt.gca().invert_yaxis()
plt.tight_layout()
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(fig_dir+'model_linemaps.png', dpi=300)

###############################################################################
# Plot Ha/Hb
#%%
indHb = np.where(lines == 4861.)
indHa = np.where(lines == 6563.)

plt.figure()
plt.title(r'H$\alpha$/H$\beta$')
plt.imshow(line_maps[indHa[0][0]]/line_maps[indHb[0][0]])

############################################################
# reading  ionic fractions
#%%
Nelements = 11

H_ionic_frac = np.zeros((2,ncell))
He_ionic_frac = np.zeros((3,ncell))
Heavy_ionic_frac = np.zeros((Nelements-2,7,ncell))

grid2 = open(model_dir+"output/grid2.out", "r")
aux = grid2.readlines()

for i in range(ncell):
    H_ionic_frac[:,i] = aux[i*Nelements].split()
    He_ionic_frac[:,i] = aux[i*Nelements+1].split()
    Heavy_ionic_frac[:,:,i] = np.array([x.split() for x in aux[i*Nelements+2:i*Nelements+2+(Nelements-2)]])

# dealocate memory 
del aux

#########################################################################
# Plot HAlpha HST image and compare projection
#########################################################################
#%%
import aplpy

imdir = 'obs_data/'
obs_imfile = 'PN_H1-19-restricted.fits'
#obs_imfile = 'PN_H1-19-SmoothSubtract.fits'
mod_imfile = map_dir+mod_id+'_model_'+str(incl_angle)+'_6563.0.fits'

gc = aplpy.FITSFigure(imdir+obs_imfile,figsize=(10,5))
gc.show_grayscale(invert=True, stretch='log',vmin=0.005,vmax=2)
#gc.recenter(258.43540*u.degree,-37.10310*u.degree,radius = (30*u.arcsec).to(u.degree))
gc.recenter(262.51065,-27.98837,width=(3.5*u.arcsec).to(u.degree).value, 
            height=(2.*u.arcsec).to(u.degree).value)
#levels = np.logspace(np.log10(0.05e33),np.log10(2e33),15)
levels = np.array([0.05,0.1,0.2,0.5,0.7,0.9,1])*1e33
#levels=10
gc.show_contour(mod_imfile,alpha=0.9, levels=levels)


plt.title(r'PN H 1-19: HST F656N H$\alpha$ scale comparison', fontsize='20')

gc.axis_labels.set_font(size=16)
gc.tick_labels.set_font(size=14)

# Salvando a figura final
plt.savefig(fig_dir+'Ha-model-contours-final.png', dpi=300, bbox_inches='tight')
plt.show()



f,ax = plt.subplots(1,3,figsize=(11,3))
p1 = ax[0].imshow(H0.mean(axis=0), origin='lower')
f.colorbar(p1, ax=ax[0])
ax[0].set_title('H density ($cm^{-3}$)')
ax[0].axis('off')
p2 = ax[1].imshow(Ne.mean(axis=0), origin='lower')
f.colorbar(p2, ax=ax[1])
ax[1].set_title('Ne ($cm^{-3}$)')
ax[1].axis('off')
p3 = ax[2].imshow(Te.mean(axis=0), origin='lower')
f.colorbar(p3, ax=ax[2])
ax[2].set_title('Te (K)')
ax[2].axis('off')
plt.tight_layout()


# Create a main matplotlib figure
fig = plt.figure(figsize=(13, 5))

# Create the first FITSFigure in a subplot
f1 = aplpy.FITSFigure(imdir+obs_imfile, figure=fig, subplot=[0.05, 0.1, 0.4, 0.8])
f1.show_colorscale()

# Create the second FITSFigure in a subplot
f2 = aplpy.FITSFigure(mod_imfile, figure=fig, subplot=[0.55, 0.1, 0.4, 0.8])
f2.show_colorscale()

# --- ADICIONE OU MODIFIQUE ESTAS LINHAS ABAIXO ---

# Configurações para a primeira imagem (HST)
f1.axis_labels.set_font(size=14)  # Tamanho do label do eixo (RA/Dec)
f1.tick_labels.set_font(size=14)  # Tamanho dos números nos eixos

# Configurações para a segunda imagem (Modelo)
f2.axis_labels.set_font(size=14)
f2.tick_labels.set_font(size=14)


# Se quiser remover os ticks de uma delas para ficar mais limpo:
#f2.hide_axis_labels()
#f2.hide_tick_labels()

plt.savefig(fig_dir+'Ha-model-comparison-with-HST.png', dpi=300, bbox_inches='tight', pad_inches=0.2)
plt.show()




#==============================================================================


#########################################################################
# Plot [OIII] HST image and compare projection
#########################################################################
#%%
import aplpy
import matplotlib.pyplot as plt
import astropy.units as u
import numpy as np

imdir = 'obs_data/'

# Arquivos
obs_imfile = 'HST-H1-19-OIII.fits'
mod_imfile = map_dir+mod_id+'_model_'+str(incl_angle)+'_5008.0.fits'


dados_oiii = fits.getdata(mod_imfile)

# Definindo os parâmetros do "Zoom"
ra_alvo = 262.51065
dec_alvo = -27.98837
largura_zoom = (3.5 * u.arcsec).to(u.degree).value
altura_zoom = (2.0 * u.arcsec).to(u.degree).value

#levels = np.array([0.05, 0.1, 0.2, 0.5, 0.7, 0.9, 1]) * 1e33
#levels = np.array([0.1, 0.5, 0.9]) * 1e33
levels = np.array([0.05, 0.1, 0.5, 0.9]) * np.nanmax(dados_oiii)


# =========================================================================
# PLOT DA IMAGEM OIII COM CONTORNOS DO MODELO
# =========================================================================

# Criando a figura diretamente com o arquivo da observação
gc = aplpy.FITSFigure(imdir + obs_imfile, figsize=(7, 5))

# Exibindo a imagem de fundo
# gc.show_colorscale(stretch='arcsinh', pmin=1, pmax=99.5)
# Se preferir a escala de cinza logarítmica invertida, comente a linha acima e use:
# gc.show_grayscale(invert=True, stretch='log', vmin=0.005, vmax=2)
gc.show_grayscale(invert=True, stretch='log', vmin=0.1, vmax=100.)

# Aplicando o corte/zoom na imagem do HST
gc.recenter(ra_alvo, dec_alvo, width=largura_zoom, height=altura_zoom)

# Adicionando os contornos do modelo por cima da imagem de OIII
gc.show_contour(mod_imfile, alpha=0.9, levels=levels)

# Ajustando o tamanho das fontes dos eixos para melhor leitura

plt.title(r'PN H 1-19: HST F502N [O III] scale comparison', fontsize='20')

gc.axis_labels.set_font(size=16)
gc.tick_labels.set_font(size=14)

# Salvando a figura final
plt.savefig(fig_dir+'OIII-model-contours-final.png', dpi=300, bbox_inches='tight')
plt.show()








#########################################################################
# Print comparison between line fluxes
#########################################################################
#%%
obs_file = 'obs_data/h1-19-obsdata-corrErr.dat'

# obs_data = read_obs_lines(obs_file) 
# mod_lines = read_model_lines(mod_dir)
# line_data = Xmatch_lines(obs_data,mod_lines,tol=3.0, blends=[1907.,3727.,7322.,7332.,5200])

print_tab_results(obs_file,model_dir)

#########################################################################
# Printing escaped SED
#########################################################################


############################################################
# Read SED file
sed = np.genfromtxt(model_dir+"output/SED.out",skip_header=4,skip_footer=4,dtype=None)

sed[:,3:] = np.where(sed[:,3:] >= 1e-2, sed[:,3:], np.nan)


############################################################
# Read ionization source file
#%%

from scipy import integrate
from astropy.constants import sigma_sb, M_sun, L_sun, M_earth
from astropy.modeling.models import BlackBody

sigma = sigma_sb.to(u.erg / u.s / u.cm**2 / u.K**4)          # Stefan-Boltzmann constant

ion_file_ind = [i for i, val in enumerate(moc_pars) if 'contShape' in val][0]

Lstar = float(moc_pars[[i for i, val in enumerate(moc_pars) if 'LStar' in val][0]][1]) * 1.e36 * u.erg / u.s 
Tstar = float(moc_pars[[i for i, val in enumerate(moc_pars) if 'TStellar' in val][0]][1]) * u.K
Rstar = np.sqrt(Lstar / (4*np.pi*sigma*Tstar**4))
Fstar = Lstar / u.cm**2 #(4*np.pi*Rstar**2) / (4*np.pi)

print("Central source with Teff= %8.3f K and L= %8.3f Lsun"%(Tstar.value,Lstar/L_sun.to(u.erg/u.s)))
bb = BlackBody(temperature=Tstar)
bb_flux = (bb(sed[:,1]*u.micron)).to(u.erg/u.cm**2/u.s/u.sr/u.AA, equivalencies=u.spectral_density(sed[:,1]*u.micron)) * 4 * np.pi * u.sr

bb_CS = BlackBody(temperature=4000*u.K)
bb_CS_flux = (bb_CS(sed[:,1]*u.micron)).to(u.erg/u.cm**2/u.s/u.sr/u.AA, equivalencies=u.spectral_density(sed[:,1]*u.micron)) * 4 * np.pi * u.sr
           
if (moc_pars[ion_file_ind][1].replace('"','') == 'blackbody'):
    bb = BlackBody(temperature=Tstar)
    ion_source_flux = (bb(sed[:,1]*u.micron)).to(u.erg/u.cm**2/u.s/u.sr/u.AA, equivalencies=u.spectral_density(sed[:,1]*u.micron)) * 4 * np.pi * u.sr
    ion_source_wave = sed[:,1]*u.micron
# else:
#     ion_source = np.genfromtxt(moc_pars[ion_file_ind][1].replace('"',''),skip_header=29,skip_footer=0,dtype=None)
#     ion_source_wave = (ion_source[:,0] * u.AA).to(u.micron)
#     ion_source_flux = ion_source[:,1] * u.erg / u.s / u.cm**2 / u.AA                # aqui é caso seja 'blackbody' no contshape

else:
    # use for Rauch stellar models
    spectrum_file = model_dir + moc_pars[ion_file_ind][1].replace("'", "").replace('"', '')
    ion_source = np.genfromtxt(spectrum_file, skip_header=0, dtype=float)
    ion_source_wave = (ion_source[:,0] * u.AA).to(u.micron)  # wavelength em microns
    ion_source_flux = ion_source[:,1] * u.erg / u.cm**2 / u.s / u.AA / u.sr  # fluxo em erg/s/cm²/Å

# scale to luminosity
ion_source_flux = ion_source_flux / np.abs(integrate.trapezoid(ion_source_flux, ion_source_wave.to(u.AA))) * Fstar
bb_flux = bb_flux / np.abs(integrate.trapezoid(bb_flux, (sed[:,1] * u.micron).to(u.AA))) * Fstar
bb_CS_flux = bb_CS_flux / np.abs(integrate.trapezoid(bb_CS_flux, (sed[:,1] * u.micron).to(u.AA))) * Fstar

# Dilute to same units in Mocassin
# user must still divide by D^2 in pc to get observed flux
ion_source_flux = ion_source_flux / (4*np.pi*(3.08e18)**2)  / dist**2 
bb_flux = bb_flux / (4*np.pi*(3.08e18)**2)  / dist**2 
bb_CS_flux = bb_CS_flux / (4*np.pi*(3.08e18)**2)  / dist**2 


# convert to Jy
ion_source_flux = ion_source_flux.to(u.Jy, equivalencies=u.spectral_density(ion_source_wave))
bb_flux = bb_flux.to(u.Jy, equivalencies=u.spectral_density(sed[:,1]*u.micron))
bb_CS_flux = bb_CS_flux.to(u.Jy, equivalencies=u.spectral_density(sed[:,1]*u.micron))

ion_source_flux = 0.8*ion_source_flux # correction for limited wavelength range and resolution



############################################################
# Read Spitzer Spectra

espectro_spitzer = pd.read_csv("obs_data/spitzer-h1-19.tbl", sep=r"\s+", header=None, usecols=[0, 1, 2], names=["wavelength_um", "flux_Jy", "flux_err"])
file_spitzer = espectro_spitzer[["wavelength_um", "flux_Jy", "flux_err"]].dropna()

espectro_spitzer_grande = pd.read_csv("obs_data/h119_high_full.tbl", sep=r"\s+", header=None, usecols=[0, 1, 2], names=["wavelength_um", "flux_Jy", "flux_err"])
file_spitzer_grande = espectro_spitzer_grande[["wavelength_um", "flux_Jy", "flux_err"]].dropna()



###############################################################################
# Plot escaped SED
#%%

rmax = (np.sqrt(X.max()**2+Y.max()**2+Z.max()**2)*u.cm).to(u.pc)
delta_r2 = ((np.diff(Z).mean()*u.cm).to(u.pc)/dist)**2

############# Applying Extinction Effect to the model SED ##########################

import extinction
from extinction import apply, fitzpatrick99, remove, Fitzpatrick99

wave = sed[:,1]
wave_micro = wave * u.micrometer
wave_ang = wave_micro.to(u.Angstrom)

flux = sed[:,2]

reddened_flux = apply(fitzpatrick99(wave_ang, 3.85, 3.32), flux) #2.95 5,27

# Extinction apply for the 4kK blackbody
#reddened_blackbody = apply(fitzpatrick99(wave_ang, 4., 3.1),bb_CS_flux)


plt.figure(figsize=(10,6))
plt.xscale('log')
plt.yscale('log')
plt.ylim(1.4675411748992377e-05,170.0818375923806)
plt.xlim(0.018690881310410183,248.64037117680854)
plt.title('Spectral Energy Distribution', fontsize=18)
plt.xlabel('$\lambda$ ($\mu$ m)', fontsize=16)
plt.ylabel(r'$F_{\nu}$ (Jy)', fontsize=16)

plt.plot(ion_source_wave, ion_source_flux, '--',label='Central Source',color='k',zorder=0)
#plt.plot(sed[:,1],sed[:,2]/rmax/(4*np.pi*dist**2) * rmax**2,'C1',label='line of sight SED',zorder=5,lw=2)

#plt.plot(sed[:,1]*u.micron, bb_flux, '--',label='Blackbody',color='C2',zorder=0)
#plt.plot(sed[:,1]*u.micron, reddened_blackbody/10, '--',label='Dereddened BB',color='C4',zorder=10,lw=3) #bb_CS_flux/6

plt.plot(sed[:,1]*u.micron,sed[:,2]/ dist**2,'C0',label='Avg. All Angles',zorder=0,lw=2)


############################################################
# Read photomery from Vizier
############################################################


from astropy.table import Table, vstack
import astropy.units as u
from astropy.units import equivalencies as eq

radius = 5
target = "PN+H1-19"
filename = 'obs_data/'+f"{target.replace(' ', '_')}_radius_{radius}.fits"  # Create a descriptive filename

if os.path.exists(filename):
    print(f"Loading data from local file: {filename}")
    IR_sed = Table.read(filename)
else:
    print(f"Downloading data for {target} (radius={radius} degrees) from Vizier...")
    IR_sed = Table.read(f"https://vizier.cds.unistra.fr/viz-bin/sed?-c={target}&-c.rs={radius}")
    print(f"Saving data to local file: {filename}")
    IR_sed.write(filename, overwrite=True)

if IR_sed:
    # Definição dos catálogos a serem incluídos
    tabnames_to_include = { 'II/298/fis', 'J/ApJS/267/37/table5', 'II/125/main', 
                           'J/ApJS/254/33/table1', 'J/AJ/115/1989/table3'
        
    }
    
    # Definição dos filtros de banda a serem excluídos
    filters_to_exclude = {
        'Gaia:G', 'Johnson:K', ':=2.17um', ':=1.65um', 'Johnson:H',
        ':=1.250um', 'Johnson:J'
    }

    print("Aplicando filtros nos dados...")
    
    # Itera sobre os dados originais e seleciona as linhas que atendem aos critérios
    filtered_rows = []
    for row in IR_sed:
        if row['_tabname'] in tabnames_to_include and row['sed_filter'] not in filters_to_exclude:
            filtered_rows.append(row)

    # --- 4. Preparação da Tabela Final ---
    if filtered_rows:
        # Cria a tabela final a partir das linhas filtradas
        tabela_final = vstack(filtered_rows)

        # Converte frequência para comprimento de onda (μm) e adiciona como nova coluna
        tabela_final['wavelength_um'] = tabela_final['sed_freq'].to(u.um, equivalencies=eq.spectral())
        
        # Ordena a tabela pelo comprimento de onda
        tabela_final.sort('wavelength_um')
        
        print(f"Filtragem concluída. {len(tabela_final)} pontos de dados restantes.")
        print("\n--- Tabela Final (Pronta para ser lida e plotada) ---")
        
        # Exibe as colunas mais importantes da tabela final
        #print(tabela_final['_tabname', 'sed_filter', 'sed_freq', 'sed_flux'])
        
    else:
        print("Nenhum dado restou após a aplicação dos filtros.")
        tabela_final = None
else:
    # Caso a busca inicial falhe
    tabela_final = None

if tabela_final is not None:
    print("Dados encontrados. Convertendo a tabela para o formato Pandas...")

    try:
        # --- A CORREÇÃO ESTÁ AQUI ---
        # Em vez de passar o objeto para o construtor do Pandas...
        # ...nós pedimos ao próprio objeto para se converter em um DataFrame.
        vizier_table = tabela_final.to_pandas()
        
        print("Conversão bem-sucedida. Salvando o arquivo CSV...")
        
        # Agora 'vizier_table' é um DataFrame do Pandas e pode ser salvo normalmente
        nome_do_arquivo = 'results/tabela_final_vizier.csv'
        vizier_table.to_csv(nome_do_arquivo, index=False, encoding='utf-8-sig')
        
        print(f"Tabela salva com sucesso no arquivo '{nome_do_arquivo}'!")

    except AttributeError:
        # Este erro acontece se o objeto não tiver o método .to_pandas()
        print("\nERRO: O objeto 'tabela_final' não possui um método '.to_pandas()'.")
        print(f"O tipo do objeto é: {type(tabela_final)}")
        print("Não foi possível converter e salvar o arquivo.")
    except Exception as e:
        # Pega outros possíveis erros durante o processo
        print(f"\nOcorreu um erro inesperado durante a conversão ou salvamento: {e}")

else:
    print("A busca não retornou dados (tabela_final é None). Nenhum arquivo foi salvo.")

tabela_final = unique(tabela_final, keys='wavelength_um')
# Ao final deste script, a variável 'tabela_final' contém os dados prontos.



###--------------- Vizier Filter to Plot only points that are > 2um


plt.errorbar(tabela_final["wavelength_um"][tabela_final["wavelength_um"] > 5], 
             tabela_final["sed_flux"][tabela_final["wavelength_um"] > 5], 
             yerr = tabela_final["sed_eflux"][tabela_final["wavelength_um"] > 5], 
             fmt='s', capsize=5, mec='k', ecolor='k',capthick=0.5,
             markeredgewidth=0.5,lw=0.5,zorder=5,label='IR Photometry',color='C3')

# plt.errorbar(tabela_final["wavelength_um"], tabela_final["sed_flux"], yerr = tabela_final["sed_eflux"], fmt='s', capsize=5, mec='k',
#             ecolor='k',capthick=0.5,markeredgewidth=0.5,lw=0.5,zorder=5,label='IR photometry',color='C3')


# Read ESO spectrum
from scipy.signal import wiener


file_eso = 'obs_data/ADP.2024-01-25T13_41_50.285.fits'

hdul = fits.open(file_eso)

header = hdul[0].header

eso_data = fits.getdata(file_eso,hdu=1)
eso_flux = eso_data['FLUX'][0] * 1.0e-16 * u.erg/u.s/u.cm**2/u.AA
eso_wave = (eso_data['WAVE'][0]*u.AA).to(u.micron)
eso_error = eso_data['ERR'][0] * 1.0e-16 * u.erg/u.s/u.cm**2/u.AA
eso_flux = eso_flux.to(u.Jy, equivalencies=u.spectral_density(eso_wave))
eso_flux = wiener((eso_flux),10)


# Reescalar

eso_flux_reesc1 = eso_flux * 1.3984719378419999

# Para plotar
plt.plot(eso_wave, eso_flux_reesc1, '-',label='ESO Spectrum',color='C4',zorder=0)
#plt.plot(eso_wave2, eso_flux_reesc2, '--',label='ESO spectrum',color='y',zorder=0)

#plt.fill_between(eso_wave, eso_flux, eso_flux2, '--',label='ESO spectrum',color='C4',zorder=0)

# O seu modelo
# plt.plot(wave_mocassin, flux_mocassin, color='red', label='MOCASSIN SED')

# plt.yscale('log')
# plt.xlabel(r'Wavelength ($\AA$)')
# plt.ylabel(r'Flux ($erg \ cm^{-2} \ s^{-1} \ \AA^{-1}$)')
plt.legend()
#plt.show()


#SPITZER data
plt.plot(file_spitzer["wavelength_um"], file_spitzer["flux_Jy"], label="LR Spitzer Spectra", linestyle="-", color='black') #purple
plt.plot(file_spitzer_grande["wavelength_um"], file_spitzer_grande["flux_Jy"], label="HR Spitzer Spectra", linestyle="-", color='red', alpha=0.5)   #darkslateblue


#Reddened Model
plt.plot(wave_ang.to(u.micron),reddened_flux/dist**2, label='Reddened SED', zorder=0,lw=2, c='g')  # extinction data plot

plt.legend()
# plt.scatter(iso_wave_s,iso_flux_s,label='ISO spectrum',alpha=0.25,s=1,c='k'

plt.tick_params(axis='both', which='major', labelsize=14)
plt.tight_layout()
plt.savefig(fig_dir+'model_escaped_SED.png', dpi=300)
plt.show()



'''

3
'dustData/astroSilD2003_base.nk' 0.69500 0.35 50
'dustData/grph1-dl.nk' 0.08 0.1 1.4
'dustData/PAHneu_30.cat' 0.00500 1e-05 0.002


2
'dustData/astroSilD2003_base.nk' 0.79500 0.07 50
'dustData/PAHneu_30.cat' 0.00500 1e-05 0.002




quite good results

3
'dustData/astroSilD2003_base.nk' 0.9000 0.17 50
'dustData/grph1-dl.nk' 0.096 0.2 1
'dustData/PAHneu_30.cat' 0.0040 1e-05 0.002

2
'dustData/astroSilD2003_base.nk' 0.7900 0.15 50
'dustData/PAHneu_30.cat' 0.00250 1e-05 0.002


'''
