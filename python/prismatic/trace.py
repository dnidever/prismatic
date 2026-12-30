#!/usr/env python
"""
Legacy trace finding and the original ``Trace``/``Traces`` classes.

Traces are found by median-binning the image in column blocks, finding
the spatial peaks in each block (`traceim`), connecting the peaks across
blocks (`tracematch`) and fitting Gaussians and polynomials to the
spatial profiles (`tracegauss`).  `trace` runs all three steps.  The
dispersion axis is assumed to be along X.

The ``Trace`` and ``Traces`` classes wrap the resulting trace
dictionaries.  They can be converted to the newer
``prismatic.aperture`` objects with `Trace.to_aperture` and
`Traces.to_apertureset`.
"""

# Imports
import numpy as np
from scipy.signal import find_peaks,argrelextrema,convolve2d
from scipy.ndimage import median_filter,uniform_filter
from scipy import stats
from scipy import ndimage
from numba import njit,jit
from dlnpyutils import utils as dln,robust,mmm,coords
from matplotlib.path import Path
from astropy.table import Table
import matplotlib.pyplot as plt
from . import extract as xtract,gauss

# Tools for tracing spectra and Trace classes

def traceim(im,nbin=50,minsigheight=3,minheight=None,hratio2=0.97,
            neifluxratio=0.3,verbose=False):
    """
    Find trace peaks in the image.  The dispersion dimension is assumed
    to be along the X-axis.

    The image is median-binned in blocks of `nbin` columns (with a second
    set of blocks offset by half a block, spliced in between), smoothed
    slightly in Y, and the local spatial maxima are found.  If `minheight`
    is not given, a height threshold is set from the background pixels
    away from the peaks.

    Parameters
    ----------
    im : numpy.ndarray
       2-D image to find the traces in.
    nbin : int, optional
       Number of columns to bin to find peaks.  Default is 50.
    minsigheight : float, optional
       Height threshold for the trace peaks based on standard deviation
       in the background pixels (median filtered).  Default is 3.
    minheight : float, optional
       Absolute height threshold for the trace peaks.  Default is to
       use `minsigheight`.
    hratio2 : float, optional
       Maximum ratio of the height two pixels away to the peak height in
       the spatial profile, e.g. height_2pixelsaway < 0.97*height_peak.
       Default is 0.97.
    neifluxratio : float, optional
       Maximum fractional difference between the peak flux in one column
       block and a neighboring column block.  Default is 0.3.
    verbose : bool, optional
       Verbose output to the screen.  Default is False.

    Returns
    -------
    xmed : numpy.ndarray
       X-values (column centers) of the column blocks of `medim`.
    medim : numpy.ndarray
       The median image of the column blocks.
    smedim : numpy.ndarray
       Slightly smoothed version of `medim` along the Y-axis.
    peaks : numpy.ndarray
       The 2-D boolean image of the local spatial peaks.
    pmask : numpy.ndarray
       The 2-D boolean mask image for the trace peak pixels (before the
       background height threshold is applied).
    xpind : numpy.ndarray
       X-indices (column blocks) of the peak pixels.
    ypind : numpy.ndarray
       Y-indices of the peak pixels.
    xindex : dict
       Index of the peaks grouped by column block (from
       ``dln.create_index``).

    Examples
    --------
    >>> xmed, medim, smedim, peaks, pmask, xpind, ypind, xindex = traceim(im)
    """
    im = im.astype(float)  # make sure it is float64, needed for njit to work right sometimes
    # This assumes that the dispersion direction is along the X-axis
    #  Y-axis is spatial dimension
    ny,nx = im.shape
    y,x = np.arange(ny),np.arange(nx)
    # Median filter in nbin column blocks all in one shot
    medim1 = dln.rebin(im,binsize=[1,nbin],med=True)
    smedim1 = uniform_filter(medim1,[3,1])  # average slightly in Y-direction
    xmed1 = dln.rebin(x,binsize=nbin,med=True)
    # half-steps
    medim2 = dln.rebin(im[:,nbin//2:],binsize=[1,nbin],med=True)
    smedim2 = uniform_filter(medim2,[3,1])  # average slightly in Y-direction
    xmed2 = dln.rebin(x[nbin//2:],binsize=nbin,med=True)
    # Splice them together
    medim = dln.splice(medim1,medim2,axis=1)
    smedim = dln.splice(smedim1,smedim2,axis=1)    
    xmed = dln.splice(xmed1,xmed2,axis=0)
    nxb = medim.shape[1]

    # Compare flux values to neighboring spatial pixels
    #  and two pixels away
    # Shift and mask wrapped values with NaN
    rollyp2 = dln.roll(smedim,2,axis=0)
    rollyp1 = dln.roll(smedim,1,axis=0)
    rollyn1 = dln.roll(smedim,-1,axis=0)
    rollyn2 = dln.roll(smedim,-2,axis=0)
    rollxp1 = dln.roll(smedim,1,axis=1)
    rollxn1 = dln.roll(smedim,-1,axis=1)
    if minheight is not None:
        height_thresh = minheight
    else:
        height_thresh = 0.0
    peaks = ( (((smedim >= rollyn1) & (smedim > rollyp1)) |
               ((smedim > rollyn1) & (smedim >= rollyp1))) &
              (rollyp2 < hratio2*smedim) & (rollyn2 < hratio2*smedim) &
	      (smedim > height_thresh))
    
    # Now require trace heights to be within ~30% of at least one neighboring
    #   median-filtered column block
    peaksht = ((np.abs(smedim[peaks]-rollxp1[peaks])/smedim[peaks] < neifluxratio) |
              (np.abs(smedim[peaks]-rollxn1[peaks])/smedim[peaks] < neifluxratio))
    ind = np.where(peaks.ravel())[0][peaksht]
    ypind,xpind = np.unravel_index(ind,peaks.shape)
    xindex = dln.create_index(xpind)
    
    # Boolean mask image for the trace peak pixels
    pmask = np.zeros(smedim.shape,bool)
    pmask[ypind,xpind] = True
    
    # Compute height threshold from the background pixels
    #  need the traces already to do this
    if minheight is None:
        # Grow peak mask by 7 pixels in spatial and 5 in dispersion direction
        #  the rest of the pixels are background
        exclude_mask = convolve2d(pmask,np.ones((7,5)),mode='same')
        backmask = (exclude_mask < 0.5)
        backpix = smedim[backmask]
        medback,sigback = backvals(backpix)
        if np.isfinite(medback)==False:
            medback = np.nanmedian(backpix)
        if np.isfinite(sigback)==False:
            sigback = np.nanstd(backpix)
        # Use the final background values to set the height threshold
        height_thresh = medback + minsigheight * sigback
        if verbose: print('height threshold',height_thresh)
        # Impose this on the peak mask
        #oldpmask = pmask
        #pmask = (smedim*pmask > height_thresh)
        #ypind,xpind = np.where(pmask)
        oldpmask = pmask
        ypind,xpind = np.where((smedim*pmask > height_thresh))
        # Create the X-values index of peaks
        xindex = dln.create_index(xpind)

    return xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex

def tracematch(xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex,
               neifluxratio=0.3,verbose=False):
    """
    Match peaks of traces across column blocks.

    Loops over the column blocks and either connects each peak to an
    existing trace (if the trace's last peak is within one row and fewer
    than 3 blocks away) or starts a new trace.  Afterward, each trace is
    extended at both ends using peaks below the height threshold whose
    height is within `neifluxratio` of the last one.

    Parameters
    ----------
    xmed : numpy.ndarray
       X-values for `medim`.
    medim : numpy.ndarray
       The median image of the column blocks.
    smedim : numpy.ndarray
       Slightly smoothed version of `medim` along the Y-axis.
    peaks : numpy.ndarray
       The 2-D boolean peaks image.
    pmask : numpy.ndarray
       The 2-D boolean mask image for the trace peak pixels.
    xpind : numpy.ndarray
       X-indices of the peak pixels.
    ypind : numpy.ndarray
       Y-indices of the peak pixels.
    xindex : dict
       Index of the peaks grouped by column block.
    neifluxratio : float, optional
       Maximum fractional height difference used when extending traces at
       their ends.  Default is 0.3.
    verbose : bool, optional
       Verbose output to the screen.  Default is False.

    Returns
    -------
    tracelist : list of dict
       List of the trace information, one dictionary per trace.
       Each trace dictionary has the keys "index", "ncol" (number of
       column blocks), "yvalues" (integer peak rows), "xbvalues" (column
       block indices), "xvalues" (column block X-centers), "heights",
       "lost" and "nbin".

    Examples
    --------
    >>> tracelist = tracematch(xmed, medim, smedim, peaks, pmask, xpind, ypind, xindex)
    """

    ny,nxb = medim.shape
    nbin = int(2*(xmed[1]-xmed[0]))
    
    # Now match up the traces across column blocks
    # Loop over the column blocks and either connect a peak
    # to an existing trace or start a new trace
    # only connect traces that haven't been "lost"
    tracelist = []
    # Looping over unique column blocks, not every one might be represented
    for i in range(len(xindex['value'])):
        ind = xindex['index'][xindex['lo'][i]:xindex['hi'][i]+1]
        nind = len(ind)
        xind = xpind[ind]
        yind = ypind[ind]
        yind.sort()    # sort y-values
        xb = xind[0]   # this column block index        

        # Deal with neighbors
        #  we shouldn't have any neighbors in Y
        if len(ind)>1:
            diff = dln.slope(np.array(yind))
            bd, = np.where(diff == 1)
            if len(bd)>0:
                torem = []
                for j in range(len(bd)):
                    lo = bd[j]
                    hi = lo+1
                    if medim[yind[lo],xb] >= medim[yind[hi],xb]:
                        torem.append(hi)
                    else:
                        torem.append(lo)
                yind = np.delete(yind,np.array(torem))
                xind = np.delete(xind,np.array(torem))            
                nind = len(yind)

        if verbose: print(i,xb,len(xind),'peaks')
        # Adding traces
        #   Loop through all of the existing traces and try to match them
        #   to new ones in this row
        tymatches = []
        for j in range(len(tracelist)):
            itrace = tracelist[j]
            y1 = itrace['yvalues'][-1]
            x1 = itrace['xbvalues'][-1]
            deltax = xb-x1
            # Only connect traces that haven't been lost
            if deltax<3:
                # Check the pmask boolean image to see if it connects
                ymatch = None
                if pmask[y1,xb]:
                    ymatch = y1
                elif pmask[y1-1,xb]:
                    ymatch = y1-1                       
                elif pmask[y1+1,xb]:
                    ymatch = y1+1

                if ymatch is not None:
                    itrace['yvalues'].append(ymatch)
                    itrace['xbvalues'].append(xb)
                    itrace['xvalues'].append(xmed[xb])
                    itrace['heights'].append(smedim[ymatch,xb])
                    itrace['ncol'] += 1                    
                    tymatches.append(ymatch)
                    if verbose: print(' Trace '+str(j)+' Y='+str(ymatch)+' matched')
                else:
                    # Lost
                    if not itrace['lost']:
                        itrace['lost'] = True
                        if verbose: print(' Trace '+str(j)+' LOST')
            # Lost, separation too large
            else:
                # Lost
                if not itrace['lost']:
                    itrace['lost'] = True
                    if verbose: print(' Trace '+str(j)+' LOST')        
        # Add new traces
        # Remove the ones that matched
        yleft = yind.copy()
        if len(tymatches)>0:
            ind1,ind2 = dln.match(yind,tymatches)
            nmatch = len(ind1)
            if nmatch>0 and nmatch<len(yind):
                yleft = np.delete(yleft,ind1)
            else:
                yleft = []
        # Add the ones that are left
        if len(yleft)>0:
            if verbose: print(' Adding '+str(len(yleft))+' new traces')
        for j in range(len(yleft)):
            # Skip traces too low or high
            if yleft[j]<2 or yleft[j]>(ny-3):
                continue
            itrace = {'index':0,'ncol':0,'yvalues':[],'xbvalues':[],'xvalues':[],'heights':[],
                      'lost':False}
            itrace['index'] = len(tracelist)+1
            itrace['ncol'] = 1
            itrace['nbin'] = nbin  # save the binning information
            itrace['yvalues'].append(yleft[j])
            itrace['xbvalues'].append(xb)
            itrace['xvalues'].append(xmed[xb])                
            itrace['heights'].append(smedim[yleft[j],xb])
            tracelist.append(itrace)
            if verbose: print(' Adding Y='+str(yleft[j]))
            
    # For each trace, check if it continues at the end, but below the nominal height threshold
    for i in range(len(tracelist)):
        itrace = tracelist[i]
        # Check lower X-values
        flag = 0
        nnew = 0
        x1 = itrace['xbvalues'][0]
        y1 = itrace['yvalues'][0]
        if x1==0 or x1==(nxb-1): continue  # at edge already
        while (flag==0):
            # Check peaks, heights must be within 30% of the height of the last one
            doesconnect = peaks[y1-1:y1+2,x1-1] & (np.abs(smedim[y1-1:y1+2,x1-1]-smedim[y1,x1])/smedim[y1,x1] < neifluxratio)
            if np.sum(doesconnect)>0:
                newx = x1-1
                if doesconnect[1]==True:
                    newy = y1
                elif doesconnect[0]==True:
                    newy = y1-1
                else:
                    newy = y1+1
                # Add new column to the trace (to beginning)
                itrace['yvalues'].insert(0,newy)
                itrace['xbvalues'].insert(0,newx)
                itrace['xvalues'].insert(0,xmed[newx])
                itrace['heights'].insert(0,smedim[newy,newx])
                itrace['ncol'] += 1
                if verbose:
                    print(' Trace '+str(i)+' Adding X='+str(newx)+' Y='+str(newy))
                # Update x1/y1
                x1 = newx
                y1 = newy
                # If at edge, stop                
                if newx==0 or newx==(nxb-1): flag = 1
                nnew += 1
            # No match
            else:
                flag = 1
        # Stuff it back in
        tracelist[i] = itrace
        
        # Check higher X-values
        flag = 0
        nnew = 0
        x1 = itrace['xbvalues'][-1]
        y1 = itrace['yvalues'][-1]
        if x1==0 or x1==(nxb-1): continue  # at edge already
        while (flag==0):
            # Check peaks, heights must be within 30% of the height of the last one
            doesconnect = peaks[y1-1:y1+2,x1+1] & (np.abs(smedim[y1-1:y1+2,x1+1]-smedim[y1,x1])/smedim[y1,x1] < neifluxratio)
            if np.sum(doesconnect)>0:
                newx = x1+1
                if doesconnect[1]==True:
                    newy = y1
                elif doesconnect[0]==True:
                    newy = y1-1
                else:
                    newy = y1+1
                # Add new column to the trace
                itrace['yvalues'].append(newy)
                itrace['xbvalues'].append(newx)
                itrace['xvalues'].append(xmed[newx])
                itrace['heights'].append(smedim[newy,newx])
                itrace['ncol'] += 1
                if verbose:
                    print(' Trace '+str(i)+' Adding X='+str(newx)+' Y='+str(newy))
                # Update x1/y1
                x1 = newx
                y1 = newy
                # If at edge, stop                
                if newx==0 or newx==(nxb-1): flag = 1
                nnew += 1
            # No match
            else:
                flag = 1      
        # Stuff it back in
        tracelist[i] = itrace

    return tracelist

def tracegauss(medim,tracelist):
    """
    Fit Gaussians to the trace spatial profiles and polynomials to the trace.

    For each trace and column block, the spatial profile in `medim` is
    taken between the `gauss.peakboundary` limits and fit with
    `gauss.gpars`.  A polynomial (order 3 to 5) is then fit to the
    Gaussian centers versus X, and another (order 2 to 4) to the sigmas.

    Parameters
    ----------
    medim : numpy.ndarray
       The median image of the column blocks.
    tracelist : list of dict
       List of the trace information from `tracematch`.

    Returns
    -------
    tracelist : list of dict
       The same list with new keys added to each trace: "gyheight",
       "gycenter", "gysigma", "gyoffset" (Gaussian parameters per column
       block), "tcoef" and "tstd" (trace polynomial and its residual
       scatter), "sigcoef" and "sigstd" (sigma polynomial and its residual
       scatter), and "xmin"/"xmax" (X-range of the trace).

    Examples
    --------
    >>> tracelist = tracegauss(medim, tracelist)
    """

    ny,nxb = medim.shape
    
    # Calculate Gaussian parameters
    nprofiles = np.sum([tr['ncol'] for tr in tracelist])
    yprofiles = np.zeros((nprofiles,50),float) + np.nan  # all bad to start
    xprofiles = np.zeros((nprofiles,50),int)
    npixprofiles = np.zeros(nprofiles,int)
    profiles = []
    trindex = np.zeros(nprofiles,int)
    count = 0
    for t,tr in enumerate(tracelist):
        for i in range(tr['ncol']):
            xlo,xhi = gauss.peakboundary(medim[:,tr['xbvalues'][i]],tr['yvalues'][i])
            #if tr['yvalues'][i]<4:        # at bottom edge
            #    lo = 4-tr['yvalues'][i]
            #    yp = np.zeros(9,float)+np.nan
            #    yp[lo:] = medim[:tr['yvalues'][i]+5,tr['xbvalues'][i]]                
            #elif tr['yvalues'][i]>(ny-5):   # at top edge
            #    hi = 9-(ny-tr['yvalues'][i])+1
            #    yp = np.zeros(9,float)+np.nan
            #    yp[:hi] = medim[tr['yvalues'][i]-4:,tr['xbvalues'][i]]
            #else:
            #    lo = tr['yvalues'][i]-4
            #    hi = tr['yvalues'][i]+5
            #    yp = medim[lo:hi,tr['xbvalues'][i]]
            #profiles[count,:] = yp
            #xp = np.arange(9)+tr['yvalues'][i]-4            
            #xprofiles[count,:] = xp
            trindex[count] = t
            xp = np.arange(xlo,xhi+1)
            yp = medim[xlo:xhi+1,tr['xbvalues'][i]]
            npix = len(xp)
            xprofiles[count,:npix] = xp
            yprofiles[count,:npix] = yp
            npixprofiles[count] = npix
            #prof1 = {'x':np.arange(xlo,xhi+1),
            #         'y':medim[xlo:xhi+1,tr['xbvalues'][i]],'index':t}
            #profiles.append(prof1)
            count += 1

    # Trim the arrays
    maxnpix = np.max(npixprofiles)
    xprofiles = xprofiles[:,:maxnpix]
    yprofiles = yprofiles[:,:maxnpix]

    # Get Gaussian parameters for all profiles at once
    #pars = gpars(xprofiles,profiles)
    pars = gauss.gpars(xprofiles,yprofiles,npixprofiles)
    # Stuff the Gaussian parameters into the list
    count = 0
    for tr in tracelist:
        tr['gyheight'] = np.zeros(tr['ncol'],float)
        tr['gycenter'] = np.zeros(tr['ncol'],float)
        tr['gysigma'] = np.zeros(tr['ncol'],float)
        tr['gyoffset'] = np.zeros(tr['ncol'],float)        
        for i in range(tr['ncol']):
            tr['gyheight'][i] = pars[count,0]
            tr['gycenter'][i] = pars[count,1]
            tr['gysigma'][i] = pars[count,2]
            tr['gyoffset'][i] = pars[count,3]            
            count += 1
            
    # Fit trace coefficients
    for tr in tracelist:
        tr['tcoef'] = None
        tr['xmin'] = np.min(tr['xvalues'])-tr['nbin']//2
        tr['xmax'] = np.max(tr['xvalues'])+tr['nbin']//2
        xt = np.array(tr['xvalues'])
        # Trace Y-position
        yt = tr['gycenter']
        norder = 3
        coef = np.polyfit(xt,yt,norder)
        resid = yt-np.polyval(coef,xt)
        std = np.std(resid)
        # Check if we need to go to 4th order
        if std>0.1:
            norder = 4
            coef = np.polyfit(xt,yt,norder)
            resid = yt-np.polyval(coef,xt)
            std = np.std(resid)
        # Check if we need to go to 5th order
        if std>0.1:
            norder = 5
            coef = np.polyfit(xt,yt,norder)
            resid = yt-np.polyval(coef,xt)
            std = np.std(resid)
        tr['tcoef'] = coef
        tr['tstd'] = std
        # Fit Gaussian sigma as well
        syt = tr['gysigma']
        norder = 2
        coef = np.polyfit(xt,syt,norder)
        resid = syt-np.polyval(coef,xt)
        std = np.std(resid)
        # Check if we need to go to 3rd order
        if std>0.05:
            norder = 3
            coef = np.polyfit(xt,syt,norder)
            resid = syt-np.polyval(coef,xt)
            std = np.std(resid)
        # Check if we need to go to 4th order
        if std>0.05:
            norder = 4
            coef = np.polyfit(xt,syt,norder)
            resid = syt-np.polyval(coef,xt)
            std = np.std(resid)
        tr['sigcoef'] = coef
        tr['sigstd'] = std
        
    return tracelist
    
def hornetrace(im,x=None,y=None,ytrace=None,err=None,off=10,backoff=50,smlen=31):
    """
    Measure the spatial profile (PSF) of a trace with the Horne (1986) method.

    The input image should only include one spectrum/trace.  The image is
    background subtracted (median of each column within `backoff` of the
    trace), pixels farther than `off` from the trace are masked, each
    column is normalized, and each row of the normalized profile is median
    filtered along X.

    Parameters
    ----------
    im : numpy.ndarray
       The image with the spectrum to trace.
    x : numpy.ndarray, optional
       The X-array for `im` (currently unused).
    y : numpy.ndarray, optional
       The Y-array for `im` (currently unused).
    ytrace : numpy.ndarray, optional
       The trace Y-position for each column.  If None, the traces are found
       and the one with the largest median height is used (3rd order fit).
    err : numpy.ndarray, optional
       The uncertainty image.  It is masked but not used in the result.
    off : int, optional
       Half-width in pixels of the region around the trace to keep.
       Default is 10.
    backoff : int, optional
       Half-width in pixels of the region used for the background.
       Default is 50.
    smlen : int, optional
       Median filter length along X.  Default is 31.

    Returns
    -------
    psf : numpy.ndarray
       The 2D normalized PSF image of the subimage within `backoff` of the
       trace (each column sums to 1).

    Examples
    --------
    >>> psf = hornetrace(im)
    """

    ny,nx = im.shape
    if x is None:
        x = np.arange(nx)
    if y is None:
        y = np.arange(ny)

    # Find the trace
    if ytrace is None:
        xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex = traceim(im)        
        tracelist = tracematch(xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex)
        if len(tracelist)>1:
            medheights = [np.median(t['heights']) for t in tracelist]
            bestind = np.argmax(medheights)
            tr = tracelist[bestind]
        else:
            tr = tracelist[0]
        tcoef = np.polyfit(tr['xvalues'],tr['yvalues'],3)
        ytrace = np.polyval(tcoef,np.arange(nx))

    ## Figure out how many pixel to use in the profile
    #maxsigma = np.max(tr['gysigma'])
    #if nprofile is None:
    #    # want 2.0*sigma on each side
    #    nprofile = int(np.ceil(4*maxsigma))
    #    if nprofile % 2 != 0:
    #        nprofile += 1
    #else:
    #    # Make sure nprofile is even
    #    if nprofile % 2 != 0:
    #        nprofile += 1
    #nhalf = nprofile//2
        
    yest = np.nanmedian(ytrace)
    # Get the subimage
    yblo = int(np.maximum(yest-backoff,0))
    ybhi = int(np.minimum(yest+backoff,ny))
    nback = ybhi-yblo
    # Background subtract
    med = np.nanmedian(im[yblo:ybhi,:],axis=0)
    medim = np.zeros(nback).reshape(-1,1) + med.reshape(1,-1)
    subim = im[yblo:ybhi,:]-medim
    subim = subim.astype(float)   # make sure they are float64    
    if err is not None:
        suberr = err[yblo:ybhi,:]
        suberr = suberr.astype(float)            
    # Mask other parts of the image
    ylo = ytrace-off - yblo
    yhi = ytrace+off - yblo
    yy = np.arange(nback).reshape(-1,1)+np.zeros(nx)
    mask = (yy >= ylo) & (yy <= yhi)
    sim = subim*mask
    if err is not None:
        serr = suberr*mask
        badpix = (serr <= 0)
        serr[badpix] = 1e20
    # Compute the profile/probability matrix from the image
    tot = np.nansum(np.maximum(sim,0),axis=0)
    tot[(tot<=0) | ~np.isfinite(tot)] = 1
    psf1 = np.maximum(sim,0)/tot
    psf = np.zeros(psf1.shape,float)
    for i in range(nback):
        psf[i,:] = dln.medfilt(psf1[i,:],smlen)
        #psf[i,:] = utils.gsmooth(psf1[i,:],smlen)        
    psf[(psf<0) | ~np.isfinite(psf)] = 0
    totpsf = np.nansum(psf,axis=0)
    totpsf[(totpsf<=0) | (~np.isfinite(totpsf))] = 1
    psf /= totpsf
    psf[(psf<0) | ~np.isfinite(psf)] = 0

    return psf
    
def marshtrace(im,x=None,y=None,nprofile=None,kind='medfilt',wings='gaussian'):
    """
    Fit spectral trace and PSF using the Marsh (1989) method.

    The input image should only include one spectrum/trace.  The spatial
    profiles are rectified onto a grid relative to the trace center and
    each rectified row is modeled along X with a median filter or a
    polynomial.

    Parameters
    ----------
    im : numpy.ndarray
       The image with the spectrum to trace.
    x : numpy.ndarray, optional
       The X-array for `im` (currently unused).
    y : numpy.ndarray, optional
       The Y-array for `im` (currently unused).
    nprofile : int, optional
       Y-profile size (made odd).  Default is None, which means it is set
       from the largest Gaussian sigma (4 sigma).
    kind : str, optional
       Kind of description to use for the PSF: "poly" or "medfilt".
       Default is "medfilt".
    wings : str, optional
       The type of wings to use: "gaussian" or "none" (currently unused).
       Default is "gaussian".

    Returns
    -------
    model : numpy.ndarray
       The 2D PSF image.
    recmodel : numpy.ndarray
       The 2D rectified PSF image.
    coefarr : numpy.ndarray
       The polynomial coefficients.  Only if `kind` is "poly".

    Raises
    ------
    NotImplementedError
       Always, after the rectified profiles are built.  This function is
       unfinished legacy development code.
    ValueError
       If `kind` is not supported (code after the NotImplementedError).
    """

    # TO DO:
    # -use input x/y arrays
    # -background subtraction
    # -gaussian wings
    
    ny,nx = im.shape
    if x is None:
        x = np.arange(nx)
    if y is None:
        y = np.arange(ny)

    # Find the trace
    xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex = traceim(im)        
    tracelist = tracematch(xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex)
    if len(tracelist)>1:
        medheights = [np.median(t['heights']) for t in tracelist]
        bestind = np.argmax(medheights)
        tr = [tracelist[bestind]]
    tracelist = tracegauss(medim,tracelist)
    tr = tracelist[0]
    ytrace = np.polyval(tr['tcoef'],np.arange(nx))

    # Figure out how many pixel to use in the profile
    maxsigma = np.max(tr['gysigma'])
    if nprofile is None:
        # want 2.0*sigma on each side
        nprofile = int(np.ceil(4*maxsigma))
        if nprofile % 2 == 0:
            nprofile += 1
    else:
        # Make sure nprofile is even
        if nprofile % 2 == 0:
            nprofile += 1
    nhalf = nprofile//2
    
    
    # -resample each column onto the integer rows
    # -can fit polynomial to each row, just like Horne/Marshall method
    # -to make the model, get the values on the integer rows, and then
    #  resample onto the correct shifted values

    #yest = np.nanmedian(ytrace)
    ## Get the subimage
    #yblo = int(np.maximum(yest-backoff,0))
    #ybhi = int(np.minimum(yest+backoff,ny))
    #nback = ybhi-yblo
    ## Background subtract
    #med = np.nanmedian(im[yblo:ybhi,:],axis=0)
    #medim = np.zeros(nback).reshape(-1,1) + med.reshape(1,-1)
    #subim = im[yblo:ybhi,:]-medim
    #subim = subim.astype(float)   # make sure they are float64    
    #off = 10
    ## Mask other parts of the image
    #ylo = ytrace-off - yblo
    #yhi = ytrace+off - yblo
    #yy = np.arange(nback).reshape(-1,1)+np.zeros(nx)
    #mask = (yy >= ylo) & (yy <= yhi)
    #sim = subim*mask

    # Get the rectified profiles
    profiles = np.zeros((tr['ncol'],nprofile),float)+np.nan
    xprofiles = np.zeros((tr['ncol'],nprofile),float)
    dxprofiles = np.zeros((tr['ncol'],nprofile),float)
    xprofile = np.arange(-nhalf,nhalf+1)
    yprofile = np.zeros((tr['ncol'],nprofile),float)
    for i in range(tr['ncol']):
        if tr['yvalues'][i]<nhalf:        # at bottom edge
            ylo = 0
            yhi = tr['yvalues'][i]+nhalf+1
            lo = nprofile-(yhi-ylo)
            hi = nprofile
            yp = np.zeros(nprofile,float)+np.nan
            yp[lo:hi] = medim[ylo:yhi,tr['xbvalues'][i]]                
        elif tr['yvalues'][i]>(ny-nhalf-1):   # at top edge
            ylo = tr['yvalues'][i]-nhalf
            yhi = ny
            lo = 0
            hi = yhi-ylo
            yp = np.zeros(nprofile,float)+np.nan
            yp[lo:hi] = medim[ylo:yhi,tr['xbvalues'][i]]
        else:
            ylo = tr['yvalues'][i]-nhalf
            yhi = tr['yvalues'][i]+nhalf+1
            yp = medim[ylo:yhi,tr['xbvalues'][i]]
        profiles[i,:] = yp
        xp = np.arange(nprofile)+tr['yvalues'][i]-nhalf
        xprofiles[i,:] = xp            
        dxp = xp-np.polyval(tr['tcoef'],tr['xvalues'][i])
        dxprofiles[i,:] = dxp
        good = np.isfinite(yp)
        yout = dln.interp(dxp[good],yp[good],xprofile,kind='quadratic',extrapolate=False)
        yprofile[i,:] = yout  #/np.nansum(yout)

    ngood = np.sum(np.isfinite(yprofile),axis=0)
    goodrows, = np.where(ngood > 0.9*profiles.shape[0])
    tot = np.sum(yprofile[:,goodrows],axis=1)
    yprofile /= tot.reshape(-1,1)   # normalizing

    raise NotImplementedError('marshtrace is unfinished (legacy development code)')
    
    # Fit each rectified row
    #   with polynomial or median filter
    coefarr = np.zeros((nprofile,6),float)
    recmodel = np.zeros((nprofile,nx),float)
    xx = np.arange(nx)
    for i in range(nprofile):
        good = np.isfinite(yprofile[:,i])
        if np.sum(good)>0.5*tr['ncol']:
            xp = np.array(tr['xvalues'])[good]
            yp = yprofile[good,i]
            # Median filter
            if kind.lower()=='medfilt':
                medpsf1 = dln.medfilt(yp,7)
                # need to extrapolate to the ends
                yout = dln.interp(xp,medpsf1,xx,kind='quadratic',extrapolate=True)
                recmodel[i,:] = yout
            # Polynomial fitting
            elif kind.lower()=='poly' or kind.lower()=='polynomial':
                medy = median_filter(yp,7)
                # calculate average sigma so chisq~Npoints
                # also, the rms
                sig = np.sqrt(np.sum((yp-medy)**2)/len(yp))
                rms = np.zeros(5,float)
                chisq = np.zeros(5,float)
                coef = np.zeros((5,6),float)
                bic = np.zeros(5,float)
                pv = np.zeros(5,float)
                for j in range(5):
                    coef[j,-(j+2):] = np.polyfit(xp,yp,j+1)
                    mp = np.polyval(coef[j,:],xp)
                    rms[j] = np.sqrt(np.mean((yp-mp)**2))
                    chisq[j] = np.sum((yp-mp)**2/sig**2)
                    lnl = -0.5*np.sum((yp-mp)**2/sig**2)-np.pi*len(yp)
                    bic[j] = (j+2)*np.log(len(yp))-2*lnl
                    pv[j] = stats.distributions.chi2.sf(chisq[j],i+2)
                bestind = np.argmin(bic)
                coefarr[i,:] = coef[bestind,:]
                recmodel[i,:] = np.polyval(coef[bestind,:],xx)

                # Use Bayesian Information Criterion (BIC)
                #  to decide which order to use
                # BIC = k*ln(n) - 2*ln(L)
                # k = number of model parameters
                # n = number of data points
                # L = the maximized value of the likelihood function of the model
                #   = -0.5*chisq - 0.5*Sum(2*pi*sigma_i**2)
                
            else:
                raise ValueError(str(kind)+' not supported')
            
    # Normalize
    recmodel /= np.sum(recmodel,axis=0).reshape(1,-1)
    
    # Now make the full model
    model = np.zeros((ny,nx),float)
    for i in range(nx):
        ymid = np.polyval(tr['tcoef'],xx[i])
        if ymid<nhalf:        # at bottom edge
            ylo = 0
            yhi = int(np.round(ymid)+nhalf+1)
            lo = nprofile-(yhi-ylo+1)
            hi = nprofile
        elif ymid>(ny-nhalf-1):   # at top edge
            ylo = int(nhalf-np.round(ymid))
            yhi = ny
            lo = 0
            hi = yhi-ylo+1
        else:
            ylo = int(np.round(ymid)-nhalf)  # index into full 2D array
            yhi = int(np.round(ymid)+nhalf+1)
            lo = 0                       # index for 9-hight recmodel array
            hi = nprofile

        xp = np.arange(ylo,yhi)
        dxp = xp-ymid
        yout = dln.interp(xprofile[lo:hi],recmodel[lo:hi,i],dxp,kind='quadratic',
                          extrapolate=False,fill_value=0.0)
        model[ylo:yhi,i] = yout

    if kind.lower()=='medfilt':
        return model,recmodel
    elif kind.lower()=='poly' or kind.lower()=='polynomial':
        return model,recmodel,coefarr      

        
    
class Traces():
    """
    Class to hold multiple spectral traces.

    Parameters
    ----------
    data : list or numpy.ndarray, optional
       A list of trace dictionaries or `Trace` objects, or a 2D image in
       which to find the traces with `trace`.  Default is None.

    Attributes
    ----------
    index : numpy.ndarray
       1-based index of the traces.
    xmin, xmax, ymin, ymax : float
       Extent of all the traces (computed once and cached).
    """

    def __init__(self,data=None):
        """
        Initialize the Traces object.

        Parameters
        ----------
        data : list or numpy.ndarray, optional
           A list of trace dictionaries or `Trace` objects, or a 2D image in
           which to find the traces.  Dictionaries are converted to `Trace`
           objects.  Default is None.
        """
        # Input a trace list or an image
        self._data = None
        self.index = None
        self._xmin = None
        self._xmax = None
        self._ymin = None
        self._ymax = None        
        # Data input
        if data is not None:
            # List of dictionaries or Trace objects
            if type(data) is list:
                self._data = data
            # Image input, find the traces
            elif type(data) is np.ndarray and data.ndim==2:
                tlist = trace(data)
                self._data = tlist
            self.index = np.arange(len(self._data))+1
            # Create the trace objects
            if isinstance(self._data[0],Trace)==False:
                data = self._data
                del self._data
                self._data = []
                for i in range(len(data)):
                    t = Trace(data[i])
                    t.index = i+1
                    self._data.append(t)

    def model(self,x=None,yr=None):
        """
        Make a 2D model image of the normalized PSFs of all the traces.

        Parameters
        ----------
        x : numpy.ndarray, optional
           X-values of the model image.  Default is 0 to ``ceil(xmax)``.
        yr : list, optional
           Y-range ``[ymin, ymax]`` of the model image.  Default is 0 to
           ``ceil(ymax)+10``.

        Returns
        -------
        psf : numpy.ndarray
           The 2D model image, the sum of the normalized trace models.

        Notes
        -----
        `xr` is only defined when `x` is None, so passing `x` raises a
        NameError.  ``np.median(t.sigma)`` is applied to the bound
        `Trace.sigma` method rather than its values.
        """
        if x is None:
            xr = [0,int(np.ceil(self.xmax))]
            x = np.arange(xr[1]-xr[0]+1)+xr[0]
        if yr is None:
            yr = [0,int(np.ceil(self.ymax))+10]
        y = np.arange(yr[1]-yr[0]+1)+yr[0]
        nx = len(x)
        ny = len(y)
        psf = np.zeros((ny,nx),float)
        for i,t in enumerate(self):
            sigma1 = np.median(t.sigma)
            yr1 = [int(np.floor(t.ymin-3*sigma1)),
                   int(np.ceil(t.ymax+3*sigma1))]
            xr1 = [int(np.floor(t.xmin)),
                   int(np.ceil(t.xmax))]
            x1 = np.arange(xr1[1]-xr1[0]+1)+xr1[0]
            psf1 = t.model(x1,yr=yr1)
            slc1 = slice(yr1[0]-yr[0], yr1[1]-yr[0]+1)
            slc2 = slice(xr1[0]-xr[0], xr1[1]-xr[0]+1)
            psf[(slc1,slc2)] += psf1
        return psf
        
    def __len__(self):
        """
        Return the number of traces.

        Returns
        -------
        int
           Number of traces (0 if there is no data).
        """
        if self._data is None:
            return 0
        else:
            return len(self._data)

    @property
    def hasdata(self):
        """
        Whether there is trace data.

        Returns
        -------
        bool
           True if trace data have been loaded.
        """
        if self._data is None:
            return False
        else:
            return True
        
    @property
    def xmin(self):
        """
        Minimum X-value of all the traces.

        Returns
        -------
        float
           The minimum `xmin` of the traces (cached).
        """
        if self._xmin is None:
            xmin = np.inf
            for t in self:
                xmin = min(xmin,t.xmin)
            self._xmin = xmin
        return self._xmin

    @property
    def xmax(self):
        """
        Maximum X-value of all the traces.

        Returns
        -------
        float
           The maximum `xmax` of the traces (cached).
        """
        if self._xmax is None:
            xmax = -np.inf
            for t in self:
                xmax = max(xmax,t.xmax)
            self._xmax = xmax
        return self._xmax

    @property
    def ymin(self):
        """
        Minimum Y-value of all the traces.

        Returns
        -------
        float
           The minimum `ymin` of the traces (cached).
        """
        if self._ymin is None:
            ymin = np.inf
            for t in self:
                ymin = min(ymin,t.ymin)
            self._ymin = ymin
        return self._ymin

    @property
    def ymax(self):
        """
        Maximum Y-value of all the traces.

        Returns
        -------
        float
           The maximum `ymax` of the traces (cached).
        """
        if self._ymax is None:
            ymax = -np.inf
            for t in self:
                ymax = max(ymax,t.ymax)
            self._ymax = ymax
        return self._ymax    
        
    def __repr__(self):
        """
        String representation with the number of traces and their extent.

        Returns
        -------
        str
           The representation string.
        """
        prefix = self.__class__.__name__ + '('
        if self.hasdata:
            body = '{:d} traces, '.format(len(self))
            body += 'X=[{:.1f},{:.1f}]'.format(self.xmin,self.xmax)
            body += ',Y=[{:.1f},{:.1f}]'.format(self.ymin,self.ymax)
        else:
            body = ''
        out = ''.join([prefix, body, ')']) +'\n'
        return out
        
    def __getitem__(self,item):
        """
        Return one trace or a subset of the traces.

        Parameters
        ----------
        item : int, slice or tuple
           An integer returns a single `Trace`; a slice or tuple returns a new
           `Traces` object (sharing the same trace data).

        Returns
        -------
        Trace or Traces
           The selected trace(s).

        Raises
        ------
        IndexError
           If an integer index is out of range.
        ValueError
           If the index type is not understood (e.g. a numpy integer).
        """
        # Single trace
        if type(item) is int:
            if item > len(self)-1:
                raise IndexError('Traces index out of range')
            # Already trace object
            if isinstance(self._data[item],Trace):
                tr = self._data[item]
            # Dictionary, make Trace
            else:
                tr = Trace(self._data[item])
                tr.index = item+1
            return tr
        # Multiple traces
        elif type(item) is tuple or type(item) is slice:
            index = np.arange(len(self))
            index = index[item]  # apply it to the indices
            data = len(index)*[None]
            for i in range(len(index)):
                data[i] = self._data[index[i]]  # by reference
            tr = Traces(data)
            tr.index = index+1
            return tr
        else:
            raise ValueError('index not understood')

    def __iter__(self):
        """
        Start iteration over the traces.

        Returns
        -------
        Traces
           This object, with its iteration counter reset.
        """
        self._count = 0
        return self
        
    def __next__(self):
        """
        Return the next trace in the iteration.

        Returns
        -------
        Trace
           The next trace.

        Raises
        ------
        StopIteration
           When there are no more traces.
        """
        if self._count < len(self):
            self._count += 1            
            return self[self._count-1]
        else:
            raise StopIteration

    def footprint(self,xr=None,yr=None):
        """
        Return an image that gives the footprints of the traces.

        The pixel value is the trace index (within 3 sigma of the trace), and 0
        where there is no trace.

        Parameters
        ----------
        xr : list, optional
           X-range ``[xmin, xmax]`` of the image.  Default is 0 to
           ``ceil(xmax)``.
        yr : list, optional
           Y-range ``[ymin, ymax]`` of the image.  Default is 0 to
           ``ceil(ymax)+10``.

        Returns
        -------
        foot : numpy.ndarray
           2D integer footprint image.
        """
        # The value will be the trace number
        if xr is None:
            xr = [0,int(np.ceil(self.xmax))]
        if yr is None:
            yr = [0,int(np.ceil(self.ymax))+10]
        nx = xr[1]-xr[0]+1
        ny = yr[1]-yr[0]+1
        foot = np.zeros((ny,nx),int)
        for i,t in enumerate(self):
            slc = t.slice(nsigma=3)
            mk = t.mask(nsigma=3)
            foot[slc][mk] = t.index
        return foot

    def overlap(self,nsigma=1):
        """
        Check the overlap of traces within a certain sigma level.

        Parameters
        ----------
        nsigma : float, optional
           Half-width of each trace footprint in units of sigma.  Default is 1.

        Returns
        -------
        olap : list of tuple
           For each trace that overlaps earlier traces, a tuple of its 1-based
           number and the index (or array of indices) of the traces it
           overlaps.
        """
        xr = [0,int(np.ceil(self.xmax))]
        yr = [0,int(np.ceil(self.ymax))+10]
        nx = xr[1]-xr[0]+1
        ny = yr[1]-yr[0]+1
        foot = np.zeros((ny,nx),int)
        olap = []
        for i in range(len(self)):
            tr = self[i]
            slc = tr.slice(nsigma=nsigma)
            msk = tr.mask(nsigma=nsigma)
            if np.sum(foot[slc][msk])>0:
                ol = ((foot[slc]>0) & msk)
                tindex = np.unique(foot[slc][ol])
                if len(tindex)==1: tindex=tindex[0]
                olap.append((i+1,tindex))
            foot[slc][msk] = tr.index
        return olap
    
    def neighbors(self,xr=None,yr=None):
        """
        Find the overlap of neighboring traces within 5 sigma.

        Parameters
        ----------
        xr : list, optional
           X-range ``[xmin, xmax]`` of the images.  Default is 0 to
           ``ceil(xmax)``.
        yr : list, optional
           Y-range ``[ymin, ymax]`` of the images.  Default is 0 to
           ``ceil(ymax)+10``.

        Returns
        -------
        foot : numpy.ndarray
           2D footprint image with the index of the last trace at each pixel.
        olap : numpy.ndarray
           2D boolean image, True where traces overlap.
        nolap : numpy.ndarray
           2D image of the number of overlaps at each pixel.
        olapindex : numpy.ndarray
           Array of shape ``[2, ny, nx]`` with the indices of the earlier and
           later trace at the overlapping pixels.
        """
        if xr is None:
            xr = [0,int(np.ceil(self.xmax))]
        if yr is None:
            yr = [0,int(np.ceil(self.ymax))+10]
        nx = xr[1]-xr[0]+1
        ny = yr[1]-yr[0]+1
        foot = np.zeros((ny,nx),int)
        nolap = np.zeros((ny,nx),int)
        olap = np.zeros((ny,nx),bool)
        trace1im = np.zeros((ny,nx),int)
        trace2im = np.zeros((ny,nx),int)        
        #olap = np.zeros((ny,nx,2),int)        
        for i,t in enumerate(self):
            slc = t.slice(nsigma=5)
            msk = t.mask(nsigma=5)
            # Overlap
            #   [slc] returns a 2D image
            #   [mk] returns a 1D subset of that
            if np.sum(foot[slc][msk])>0:
                ol = ((foot[slc]>0) & msk)
                olap[slc][ol] = True
                nolap[slc][ol] += 1
                trace1im[slc][ol] = np.unique(foot[slc][ol])[0]  # previous value
                trace2im[slc][ol] = t.index
                foot[slc][msk] = t.index
            # No overlap, add this trace index
            else:
                foot[slc][msk] = t.index
        olapindex = np.stack((trace1im,trace2im))
        return foot,olap,nolap,olapindex
    
    def extract(self,im,recenter=False):
        """
        Extract the spectra from an image.

        Not implemented yet; the method does nothing and returns None.

        Parameters
        ----------
        im : numpy.ndarray
           The 2D image.
        recenter : bool, optional
           Recenter the traces on the image.  Default is False.
        """
        pass
        
    def copy(self):
        """
        Return a copy of the Traces object.

        The list is copied, but the trace objects in it are shared.

        Returns
        -------
        Traces
           The new object.
        """
        return Traces(self._data.copy())

    def to_apertureset(self,shape=None):
        """
        Convert to a ``prismatic.aperture.ApertureSet``.

        Parameters
        ----------
        shape : tuple, optional
           Image shape passed to the ApertureSet.  Default is None.

        Returns
        -------
        ApertureSet
           The apertures, one per trace, with ids 0, 1, 2, ...
        """
        from .aperture import ApertureSet
        return ApertureSet([t.to_aperture(id=i) for i,t in enumerate(self)],shape=shape)
        
    def plot(self,**kwargs):
        """
        Plot all the trace centers with matplotlib.

        Parameters
        ----------
        **kwargs : dict
           Keyword arguments passed to ``matplotlib.pyplot.plot``.
        """
        for t in self:
            t.plot(**kwargs)
        
class Trace(object):
    """
    Class for a single spectral trace.

    Parameters
    ----------
    data : dict, numpy.ndarray, list or table, optional
       A trace dictionary from the trace finder (`trace`/`tracegauss`),
       vertex information (x/y points), or polynomial coefficients.
    kind : str, optional
       The type of trace: "vertex" (default) or "poly".  It is set to
       "dict" when a dictionary is input.

    Attributes
    ----------
    kind : str
       The type of trace: "dict", "vertex" or "poly".
    index : int
       1-based trace number (set by `Traces`).

    Raises
    ------
    ValueError
       If the data do not match `kind`, or `kind` is not supported.
    NotImplementedError
       For kind="vertex", since vertex traces are not implemented yet.
    """
    
    def __init__(self,data=None,kind='vertex'):
        """
        Initialize the Trace object.

        Parameters
        ----------
        data : dict, numpy.ndarray, list or table, optional
           A trace dictionary, vertex data, or polynomial coefficients.
        kind : str, optional
           The type of trace: "vertex" (default) or "poly".
        """
        # data: points or coefficients
        # kind: vertex or poly
        self.kind = kind
        self._polygondict = {}
        self._maskdict = {}

        self._data = None
        self._coef = None
        # Dictionary from the trace finder (trace/tracegauss)
        if isinstance(data,dict):
            self.kind = 'dict'
            self._data = data
            self._coef = data.get('tcoef')
        # Vertex
        elif self.kind=='vertex':
            if self.__isvertexdata(data):
                # Reformat the vertex data
                self._data = self.__reformat_vertexdata(data)
                # Calculate the cubic spline coefficients between the vertices
                self._coef = self.__spline_coeffs(self._data)
            else:
                raise ValueError('Must have vertex data for kind=vertex')
        # Polynomial
        elif self.kind=='poly':
            if self.__isvertexdata(data):
                self._data = self.__reformat_vertexdata(data)
                self._coef = self.__polyfit_vertexdata(self._data)
            elif isinstance(data,np.ndarray) and data.ndim==1 and data.size > 0:
                self._coef = data
            elif isinstance(data,list) and np.array(data).ndim==1 and dln.size(data)>0:
                self._coef = np.atleast_1d(data).astype(float)
            else:
                raise ValueError('Must input either vertex data or polynomial coefficients for kind=poly')
        else:
            raise ValueError(str(kind)+' not supported')
        
        
    def __call__(self,x=None,xr=None,step=1):
        """
        Return the trace path.

        Parameters
        ----------
        x : numpy.ndarray, optional
           The independent variable (X-values for "poly" and "dict" traces;
           for "vertex" traces it would be a parametric value from 0 to 1).
           Default is the trace X-range from the trace data in steps of `step`.
        xr : list, optional
           Range ``[xlo, xhi]`` of the independent variable (unit steps,
           `xhi` excluded).  Only used if `x` is None.
        step : float, optional
           Step size used with the default X-range.  Default is 1.

        Returns
        -------
        out : numpy.ndarray
           Array of shape ``[N, 2]`` with the x-values in column 0 and the
           y-values in column 1.

        Raises
        ------
        ValueError
           If there is no trace data or the kind is not supported.
        NotImplementedError
           For vertex traces.

        Examples
        --------
        >>> pts = tr(x)
        """
        if self._coef is None:
            raise ValueError('No trace data yet')
        if x is None and xr is None:
            x = np.arange(np.floor(self._data['xmin']),np.ceil(self._data['xmax'])+1,step)
        if x is None and xr is not None:
            x = np.arange(xr[0],xr[1])
        # Get the curve/path
        if self.kind=='vertex':
            raise NotImplementedError('vertex traces are not implemented yet')
        elif self.kind in ['poly','dict']:
            y = np.polyval(self._coef,x)
            out = np.zeros((len(x),2))
            out[:,0] = x
            out[:,1] = y
        else:
            raise ValueError(str(self.kind)+' not supported')
        return out

    def model(self,xr=None,yr=None):
        """
        Return a normalized 2D image model of the trace.

        Each column is a unit-area Gaussian with the trace center and sigma
        from the "tcoef" and "sigcoef" polynomials.

        Parameters
        ----------
        xr : list, optional
           X-range ``[xlo, xhi]`` (`xhi` excluded, unless equal to `xlo`).
           Default is the trace X-range.
        yr : list, optional
           Y-range ``[ylo, yhi]`` (`yhi` excluded).  Default is the range of
           the trace Y-values +/-3 sigma.

        Returns
        -------
        psf : numpy.ndarray
           The 2D model image, shape ``[ny, nx]``.

        Notes
        -----
        The default `yr` uses ``np.median(self.sigma)`` on the bound `sigma`
        method, which fails; pass `yr` explicitly.
        """
        if xr is None:
            xr = [int(np.ceil(self.xmin)),int(np.floor(self.xmax))]
        if yr is None:
            sigma = np.median(self.sigma)
            yr = [int(np.floor(np.min(self.y)-3*sigma)),
                  int(np.ceil(np.max(self.y)+3*sigma))]
        if xr[0]!=xr[1]:
            x = np.arange(xr[0],xr[1])  # do not include end point
        else:
            x = np.array([xr[0]])
        y = np.arange(yr[0],yr[1])
        ycen = np.polyval(self._data['tcoef'],x)
        ysigma = np.polyval(self._data['sigcoef'],x)
        # subtract minimum y
        ycenrel = ycen - yr[0]
        yrel = y-yr[0]
        psf = gauss.gvals(ycenrel,ysigma,yrel)
        return psf

    def __isvertexdata(self,data):
        """
        Determine if data contains vertex information.

        Parameters
        ----------
        data : object
           The input data.

        Returns
        -------
        bool
           True for a numeric 2D array with one dimension of size 2, a list or
           tuple of x/y pairs, or a structured array or Table with "x" and "y"
           columns.
        """
        result = False
        # 2D array
        if isinstance(data,np.ndarray) and data.ndim==2 and \
           (data.shape[0]==2 or data.shape[1]==2) and data.dtype.kind in ['f','i','u']:
            result = True
        # List or tuple of x/y pairs
        elif (isinstance(data,list) or isinstance(data,tuple)) and dln.size(data[0])==2:
            result = True
        # Numpy structures array with x/y values
        elif isinstance(data,np.ndarray) and data.dtype.names is not None and \
            'x' in data.dtype.names and 'y' in data.dtype.names:
            result = True
        # Table with x/y values
        elif isinstance(data,Table) and 'x' in data.colnames and 'y' in data.colnames:
            result = True
        return result

    def __reformat_vertexdata(self,data):
        """
        Reformat vertex data into a common format.

        Parameters
        ----------
        data : numpy.ndarray, list, tuple or astropy.table.Table
           Vertex data (see `__isvertexdata`).

        Returns
        -------
        vertex : numpy.ndarray
           Array of shape ``[N, 2]`` with x in column 0 and y in column 1.

        Raises
        ------
        ValueError
           If the vertex data are not understood.
        """
        # 2D array
        if isinstance(data,np.ndarray) and data.ndim==2 and \
           (data.shape[0]==2 or data.shape[1]==2) and data.dtype.kind in ['f','i','u']:
            if data.shape[0]==2:
                vertex = data.copy().astype(float).T
            else:
                vertex = data.copy().astype(float)
        # List or tuple of x/y pairs
        elif (isinstance(data,list) or isinstance(data,tuple)) and dln.size(data[0])==2:
            x = [d[0] for d in data]
            y = [d[1] for d in data]
            vertex = np.zeros([len(x),2],float)
            vertex[:,0] = x
            vertex[:,1] = y
        # Numpy structures array with x/y values
        elif isinstance(data,np.ndarray) and data.dtype.names is not None and \
            'x' in data.dtype.names and 'y' in data.dtype.names:
            vertex = np.zeros([len(data),2],float)
            vertex[:,0] = data['x']
            vertex[:,1] = data['y']
        # Table with x/y values
        elif isinstance(data,Table) and 'x' in data.colnames and 'y' in data.colnames:
            vertex = np.zeros([len(data),2],float)
            vertex[:,0] = data['x']
            vertex[:,1] = data['y']
        else:
            raise ValueError('vertex data not understood')
        return vertex

    def __polyfit_vertexdata(self,data):
        """
        Fit a polynomial to vertex data.

        The order is increased from 1 until the RMS of the residuals is below
        1% of the standard deviation of the y-values, or 7 fits have been done
        (order 7).

        Parameters
        ----------
        data : numpy.ndarray
           Vertex data of shape ``[N, 2]``.

        Returns
        -------
        coef : numpy.ndarray
           Polynomial coefficients, highest order first.
        """
        order = 1
        flag = False
        count = 0
        std = np.std(data[:,1])
        while (flag==False):
            coef = np.polyfit(data[:,0],data[:,1],order)
            resid = np.polyval(coef,data[:,0])-data[:,1]
            rms = np.sqrt(np.mean(resid**2))
            count += 1
            order += 1
            if rms<0.01*std or count>6:
                flag = True
        return coef

    def __spline_coeffs(self,data):
        """
        Calculate the cubic spline coefficients between the vertices.

        Parameters
        ----------
        data : numpy.ndarray
           Vertex data of shape ``[N, 2]``.

        Raises
        ------
        NotImplementedError
           Always; vertex traces are not implemented yet.
        """
        # To be replaced by the parametric Aperture/Trace (DESIGN.md, milestone 2)
        raise NotImplementedError('vertex traces are not implemented yet')
    
    def __len__(self):
        """
        Return the length of the trace object.

        Returns
        -------
        int
           1 if there is trace data, otherwise 0.
        """
        if self._data is None:
            return 0
        else:
            return 1

    @property
    def size(self):
        """
        Size of the trace data.

        Returns
        -------
        int
           Number of entries in the trace data (0 if there is none).
        """
        if self._data is None:
            return 0
        else:
            return len(self._data)
        
    def __repr__(self):
        """
        String representation with the trace extent.

        Returns
        -------
        str
           The representation string.
        """
        prefix = self.__class__.__name__ + '('
        if self.hasdata:
            body = 'X=[{:.1f},{:.1f}]'.format(self.xmin,self.xmax)
            body += ',Y=[{:.1f},{:.1f}]'.format(self.ymin,self.ymax)
        else:
            body = ''
        out = ''.join([prefix, body, ')']) +'\n'
        return out

    def __array__(self):
        """
        Return the main data array.

        Returns
        -------
        numpy.ndarray
           The trace Y-values (see `data`).
        """
        return self.data

    @property
    def hasdata(self):
        """
        Whether there is trace data.

        Returns
        -------
        bool
           True if trace data have been loaded.
        """
        if self._data is None:
            return False
        else:
            return True

    @property
    def x(self):
        """
        X-values of the trace column blocks.

        Returns
        -------
        list or None
           The "xvalues" of the trace data, or None if there is no data.
        """
        if self._data is None:
            return None
        else:
            return self._data['xvalues']

    @property
    def y(self):
        """
        Y-values (peak rows) of the trace column blocks.

        Returns
        -------
        list or None
           The "yvalues" of the trace data, or None if there is no data.
        """
        if self._data is None:
            return None
        else:
            return self._data['yvalues']        
        
    @property
    def data(self):
        """
        The trace Y-positions over the default X-range.

        Returns
        -------
        numpy.ndarray or None
           Y-values of the trace path, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        return self()[:,1]

    @property
    def pars(self):
        """
        The trace polynomial coefficients.

        Returns
        -------
        numpy.ndarray or None
           The "tcoef" of the trace data, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        return self._data['tcoef']
    
    @property
    def xmin(self):
        """
        Minimum X-value of the trace.

        Returns
        -------
        float or None
           The "xmin" of the trace data, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        return self._data['xmin']

    @property
    def xmax(self):
        """
        Maximum X-value of the trace.

        Returns
        -------
        float or None
           The "xmax" of the trace data, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        return self._data['xmax']    

    @property
    def ymin(self):
        """
        Minimum Y-value of the trace path.

        Returns
        -------
        float or None
           Minimum of the trace Y-positions, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        return np.min(self()[:,1])

    @property
    def ymax(self):
        """
        Maximum Y-value of the trace path.

        Returns
        -------
        float or None
           Maximum of the trace Y-positions, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        return np.max(self()[:,1])        
    
    #@property
    #def sigma(self):
    #    if self.hasdata==False:
    #        return None
    #    return self._data['gysigma']

    @property
    def coef(self):
        """
        The trace polynomial coefficients.

        Returns
        -------
        numpy.ndarray or None
           The "tcoef" of the trace data, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        else:
            return self._data['tcoef']

    @property
    def sigcoef(self):
        """
        The polynomial coefficients of the Gaussian sigma.

        Returns
        -------
        numpy.ndarray or None
           The "sigcoef" of the trace data, or None if there is no data.
        """
        if self.hasdata==False:
            return None
        else:
            return self._data['sigcoef']        

    def sigma(self,x=None,xr=None):
        """
        Return the Gaussian sigma for x values.

        Parameters
        ----------
        x : numpy.ndarray, optional
           X-values.  Default is ``arange(xmin, xmax)``.
        xr : list, optional
           X-range ``[xlo, xhi]`` (unit steps, `xhi` excluded).  Only used if
           `x` is None.

        Returns
        -------
        numpy.ndarray
           Gaussian sigma from the "sigcoef" polynomial.
        """
        if x is None and xr is None:
            x = np.arange(self.xmin,self.xmax)
        if x is None and xr is not None:
            x = np.arange(xr[0],xr[1])
        return np.polyval(self.sigcoef,x)

    def amplitude(self,x=None,xr=None):
        """
        Return the Gaussian amplitude of a unit-area profile for x values.

        Parameters
        ----------
        x : numpy.ndarray, optional
           X-values.  Default is ``arange(xmin, xmax)``.
        xr : list, optional
           X-range ``[xlo, xhi]`` (unit steps, `xhi` excluded).  Only used if
           `x` is None.

        Returns
        -------
        numpy.ndarray
           ``1/(sigma*sqrt(2*pi))``.
        """
        if x is None and xr is None:
            x = np.arange(self.xmin,self.xmax)
        if x is None and xr is not None:
            x = np.arange(xr[0],xr[1])
        sig = self.sigma(x)
        # Gaussian area is A = ht*wid*sqrt(2*pi)
        # ht = 1/(sigma*np.sqrt(2*np.pi)
        return 1/(sig*np.sqrt(2*np.pi))
    
    def fit(self,image,initpos=None):
        """
        Fit a trace to an image.

        Finds all the traces in the image with `trace` and keeps the one
        closest to `initpos`, or the brightest one (largest median height) if
        no position is given.  The result is stored in the object.

        Parameters
        ----------
        image : numpy.ndarray
           The 2D image.
        initpos : list or tuple, optional
           Initial guess position ``(X, Y)``.  Default is None.

        Raises
        ------
        ValueError
           If `initpos` does not have 2 elements.

        Notes
        -----
        Only the trace data are replaced; `kind` and the stored coefficients
        are not updated.
        """
        if initpos is not None:
            if len(initpos)!=2:
                raise ValueError("Initial guess position must have 2 elements (X,Y)")
        # Find tracing in the image
        trlist = trace(image)
        # Find the traces closest to the initial guess position
        medheight = np.zeros(len(trlist),float)
        dist = np.zeros(len(trlist),float)+999999.
        for i,tr in enumerate(trlist):
            medheight[i] = np.nanmedian(tr['heights'])
            if initpos is not None:
                if tr['xmin'] <= initpos[0] and tr['xmax'] >= initpos[0]:
                    yval = np.polyval(tr['tcoef'],initpos[0])
                    dist[i] = np.abs(yval-initpos[1])
        # Using initial position
        if initpos is not None:
            bestind = np.argmin(dist)
        else:
            # use brightest trace, based on height
            bestind = np.argmax(medheight)
        self._data = trlist[bestind]
    
    def dispersionaxis(self):
        """
        Determine the dispersion axis.

        Not implemented yet; the method does nothing and returns None.
        """
        pass
        # Determine dispersion axis
        #  the axis with no ambiguities/degeneracies, single-valued

    def polygon(self,nsigma=2.5,step=50):
        """
        Return the polygon of the trace area (cached).

        Parameters
        ----------
        nsigma : float, optional
           Half-width of the polygon in units of the Gaussian sigma.
           Default is 2.5.
        step : int, optional
           Step in X between the polygon vertices.  Default is 50.

        Returns
        -------
        pts : numpy.ndarray
           Polygon vertices, shape ``[N, 2]`` (x, y).
        """
        # cache result to make future calls faster
        key = '{:.1f}-{:d}'.format(nsigma,step)
        pts = self._polygondict.get(key)
        if pts is None:
            pts = self.dopolygon(nsigma=nsigma,step=step)
            self._polygondict[key] = pts
        return pts
        
    def dopolygon(self,nsigma=2.5,step=50):
        """
        Compute the polygon of the trace area.

        Parameters
        ----------
        nsigma : float, optional
           Half-width of the polygon in units of the Gaussian sigma.
           Default is 2.5.
        step : int, optional
           Step in X between the polygon vertices.  Default is 50.

        Returns
        -------
        pts : numpy.ndarray
           Polygon vertices, shape ``[N, 2]`` (x, y): the lower edge followed
           by the upper edge in reverse order.
        """
        cpts = self(step=step)  # center of fiber, x/y
        sigma = np.polyval(self._data['sigcoef'],cpts[:,0])
        x = np.append(cpts[:,0],np.flip(cpts[:,0]))
        y = np.append(cpts[:,1]-nsigma*sigma,np.flip(cpts[:,1]+nsigma*sigma))
        pts = np.stack((x,y)).T  # [N,2]
        return pts

    def slice(self,nsigma=2.5):
        """
        Return slices for the part of an image needed for this trace.

        Parameters
        ----------
        nsigma : float, optional
           Half-width of the region in units of the Gaussian sigma.
           Default is 2.5.

        Returns
        -------
        slcy : slice
           Slice in Y (start clipped at 0).
        slcx : slice
           Slice in X (start clipped at 0).
        """
        pts = self.polygon(nsigma=nsigma)
        # Clip at zero: a negative start would wrap around (empty slice)
        ymin = max(int(np.floor(np.min(pts[:,1]))),0)
        ymax = int(np.ceil(np.max(pts[:,1])))
        xmin = max(int(np.floor(np.min(pts[:,0]))),0)
        xmax = int(np.ceil(np.max(pts[:,0])))
        return slice(ymin,ymax),slice(xmin,xmax)

    def mask(self,nsigma=2.5):
        """
        Return a mask of the trace area (cached).

        Parameters
        ----------
        nsigma : float, optional
           Half-width of the mask in units of the Gaussian sigma.
           Default is 2.5.

        Returns
        -------
        msk : numpy.ndarray
           2D boolean mask for the subimage given by `slice`.
        """
        # cache result to make future calls faster
        key = '{:.1f}'.format(nsigma)
        msk = self._maskdict.get(key)
        if msk is None:
            msk = self.domask(nsigma=nsigma)
            self._maskdict[key] = msk
        return msk
        
    def domask(self,nsigma=2.5):
        """
        Compute a mask of the trace area.

        The mask is to be used with the subimage returned by `slice`.

        Parameters
        ----------
        nsigma : float, optional
           Half-width of the mask in units of the Gaussian sigma.
           Default is 2.5.

        Returns
        -------
        msk : numpy.ndarray
           2D boolean mask, True for pixels inside the trace polygon.
        """
        # This should be used with the image return in combination with slice()
        slcy,slcx = self.slice(nsigma=nsigma)
        pts = self.polygon(nsigma=nsigma,step=50)
        nx = slcx.stop-slcx.start
        ny = slcy.stop-slcy.start
        x = np.arange(0,nx)
        y = np.arange(0,ny)
        xpoly = pts[:,0]-slcx.start
        ypoly = pts[:,1]-slcy.start
        xx,yy = np.meshgrid(x,y)
        # find the points that are inside
        tupVerts = list(zip(xpoly,ypoly))
        points = np.vstack((xx.ravel(),yy.ravel())).T
        p = Path(tupVerts) # make a polygon
        inside = p.contains_points(points)  # this takes some time, 17ms
        msk = inside.reshape(ny,nx)
        return msk

    def overlap(self,tr,nsigma=1.0):
        """
        Check if this trace overlaps another one.

        Parameters
        ----------
        tr : Trace
           The other trace.
        nsigma : float, optional
           Half-width of the trace polygons in units of sigma.  Default is 1.0.

        Returns
        -------
        bool
           True if the polygons overlap.

        Raises
        ------
        ValueError
           If `tr` is not a Trace object.
        """
        if isinstance(tr,Trace)==False:
            raise ValueError("Input is not a Trace object")
        pts1 = self.polygon(nsigma=nsigma)
        pts2 = tr.polygon(nsigma=nsigma)        
        return coords.doPolygonsOverlap(pts1[:,0],pts1[:,1],pts2[:,0],pts2[:,1])

    def optimal(self,im):
        """
        Measure the optimal-extraction PSF on the image.

        Parameters
        ----------
        im : numpy.ndarray
           The 2D image.

        Returns
        -------
        psf : numpy.ndarray
           The empirical PSF from ``extract.optimalpsf``.
        """
        pts = self()
        ytrace = pts[:,1]
        psf = xtract.optimalpsf(im,ytrace,off=10,backoff=50,smlen=31)
        return psf
    
    def extract(self,image,errim=None,kind='psf',recenter=False,resize=False,skyfit=False):
        """
        Extract the spectrum from an image.

        Parameters
        ----------
        image : numpy.ndarray
           The 2D image with the spectrum to extract.
        errim : numpy.ndarray, optional
           The 2D uncertainty image for `image`.
        kind : str, optional
           The type of extraction to perform: "boxcar", "psf", "optimal", or
           "perfectionism" (not implemented).  Default is "psf".
        recenter : bool, optional
           Recenter the PSF on the image.  Default is False.
        resize : bool, optional
           Resize the Gaussian sigma value of the trace.  Default is False.
        skyfit : bool, optional
           Fit background for each column (PSF extraction only).
           Default is False.

        Returns
        -------
        tab : numpy.ndarray
           Structured array of extracted results.  At minimum has "flux".  The
           exact columns depend on the input parameters.

        Raises
        ------
        NotImplementedError
           For kind="perfectionism".

        Examples
        --------
        >>> tab = tr.extract(im, err, kind='psf')
        """
        # Get subimage
        slc = self.slice(nsigma=5)
        msk = self.mask(nsigma=5)
        xr = [slc[1].start,slc[1].stop]
        yr = [slc[0].start,slc[0].stop]
        im = image[slc].copy()
        im *= msk  # apply the mask
        if errim is not None:
            err = errim[slc]
        else:
            err = None
        psf = self.model(xr=xr,yr=yr)
        # Recenter/Resize the trace
        if recenter or resize:
            sh = im.shape
            xhalf = sh[1]//2
            # First fit the PSF peak
            medpsf = np.median(psf[:,xhalf-50:xhalf+50],axis=1)
            psfgpars,psfgcov = dln.gaussfit(np.arange(len(medpsf)),medpsf,binned=True)
            # Then fit the image peak
            medim = np.median(im[:,xhalf-50:xhalf+50],axis=1)
            initpar = psfgpars
            pkind = np.argmax(medpsf)
            initpar[0] = medim[pkind]
            bounds = [np.zeros(4,float)-np.inf,np.zeros(4,float)+np.inf]
            bounds[0][0] = 0
            bounds[0][1] = initpar[1]-2
            bounds[1][1] = initpar[1]+2            
            bounds[0][2] = 0
            imgpars,imgcov = dln.gaussfit(np.arange(len(medim)),medim,initpar=initpar,binned=True,bounds=bounds)
            # Make new shifted trace object
            tr = self.copy()
            if recenter:
                shift = imgpars[1]-psfgpars[1]
                tr._data['tcoef'][-1] += shift
            if resize:
                scale_sigma = imgpars[2]/psfgpars[2]                
                tr._data['sigcoef'] *= scale_sigma
            # Get new slice/mask/subimage, etc.
            slc = tr.slice(nsigma=5)
            msk = tr.mask(nsigma=5)
            xr = [slc[1].start,slc[1].stop]
            yr = [slc[0].start,slc[0].stop]
            im = image[slc].copy()
            im *= msk  # apply the mask
            if errim is not None:
                err = errim[slc]
            else:
                err = None
            psf = tr.model(xr=xr,yr=yr)
        # Use original trace
        else:
            tr = self
            
        # Do the extraction
        # -- Boxcar --
        if kind=='boxcar':
            pmsk = (msk & (psf > 0.005))
            boxflux = np.nansum(pmsk*im,axis=0)
            if err is not None:
                boxerr = np.sqrt(np.nansum(msk*err**2,axis=0))
                dt = [('flux',float),('err',float)]
                tab = np.zeros(len(boxflux),dtype=np.dtype(dt))
                tab['flux'] = boxflux
                tab['err'] = boxerr
            else:
                dt = [('flux',float)]
                tab = np.zeros(len(boxflux),dtype=np.dtype(dt))
                tab['flux'] = boxflux
                
        # -- Optimal extraction --
        elif kind=='optimal':
            pts = tr(xr=xr)
            ytrace = pts[:,1]  # absolute 
            ytrace -= yr[0]    # for subimage
            pmsk = (msk & (psf > 0.005))
            im *= pmsk
            out = xtract.extract_optimal(im,ytrace,imerr=err,verbose=False)
            flux,fluxerr,trace,opsf = out
            dt = [('flux',float),('err',float),('trace',float),('sky',float),('skyerr',float)]
            tab = np.zeros(len(flux),dtype=np.dtype(dt))
            tab['flux'] = flux
            tab['err'] = fluxerr
            tab['trace'] = trace
            #tab['sky'] = sky
            #tab['skyerr'] = skyerr
            
        # -- PSF extraction --
        elif kind=='psf':
            out = xtract.extract_psf(im,psf,err=err,skyfit=skyfit)
            if skyfit:
                flux,fluxerr,sky,skyerr = out
                dt = [('flux',float),('err',float),('sky',float),('skyerr',float)]
                tab = np.zeros(len(flux),dtype=np.dtype(dt))
                tab['flux'] = flux
                tab['err'] = fluxerr
                tab['sky'] = sky
                tab['skyerr'] = skyerr
            else:
                flux,fluxerr = out
                dt = [('flux',float),('err',float)]
                tab = np.zeros(len(flux),dtype=np.dtype(dt))
                tab['flux'] = flux
                tab['err'] = fluxerr                
        # -- Spectro-perfectionism --
        elif kind=='perfectionism':
            pts = tr(xr=xr)
            ytrace = pts[:,1]  # absolute 
            ytrace -= yr[0]    # for subimage
            pmsk = (msk & (psf > 0.005))
            im *= pmsk
            raise NotImplementedError('spectroperfectionism extraction is not wired in yet (see specperfect.PSF.fit)')
            flux,fluxerr,trace,psf = out
            dt = [('flux',float),('err',float)]
            tab = np.zeros(len(flux),dtype=np.dtype(dt))
            tab['flux'] = flux
            tab['err'] = fluxerr            
            
        return tab
                                      
    def to_aperture(self,id=None):
        """
        Convert to a ``prismatic.aperture.Trace``.

        The new trace has an arc-length centerline and a Gaussian profile.

        Parameters
        ----------
        id : int, optional
           The aperture id.  Default is the trace `index`, if set.

        Returns
        -------
        prismatic.aperture.Trace
           The converted trace.

        Raises
        ------
        ValueError
           For a "poly" trace without xmin/xmax.
        NotImplementedError
           For other kinds of traces.
        """
        from .aperture import Trace as ApTrace, Centerline
        if id is None:
            id = getattr(self,'index',None)
        if self.kind=='dict':
            return ApTrace.from_tracefinder(self._data,id=id)
        if self.kind=='poly' and self._coef is not None:
            xmin = self._data['xmin'] if self._data is not None and 'xmin' in self._data else None
            xmax = self._data['xmax'] if self._data is not None and 'xmax' in self._data else None
            if xmin is None or xmax is None:
                raise ValueError('poly trace needs xmin/xmax to convert to an Aperture')
            return ApTrace(Centerline.from_poly(self._coef,xmin,xmax),id=id)
        raise NotImplementedError('cannot convert a '+str(self.kind)+' trace to an Aperture yet')

    def copy(self):
        """
        Return a copy of the trace.

        Returns
        -------
        Trace
           The new trace.  For "dict" traces the dictionary values are copied.
        """
        if self.kind=='dict':
            new = Trace({k:(v.copy() if hasattr(v,'copy') else v) for k,v in self._data.items()})
        else:
            new = Trace(self._data.copy() if self._data is not None else self._coef.copy(),kind=self.kind)
        if hasattr(self,'index'):
            new.index = self.index
        return new

    def read(self,filename):
        """
        Read from a file.

        Not implemented yet; the method does nothing and returns None.

        Parameters
        ----------
        filename : str
           The file name.
        """
        pass

    def save(self,filename):
        """
        Write to a file.

        Not implemented yet; the method does nothing and returns None.

        Parameters
        ----------
        filename : str
           The file name.
        """
        pass
    
    def plot(self,**kwargs):
        """
        Plot the trace center with matplotlib.

        Parameters
        ----------
        **kwargs : dict
           Keyword arguments passed to ``matplotlib.pyplot.plot``.
        """
        pts = self()
        plt.plot(pts[:,0],pts[:,1],**kwargs)


def backvals(backpix):
    """
    Estimate the median and sigma of background pixels.

    Iteratively rejects pixels above median + 3 sigma (sigma from the
    median absolute deviation) until both values change by less than 1%,
    or after 12 iterations.

    Parameters
    ----------
    backpix : numpy.ndarray
       The background pixel values.

    Returns
    -------
    medback : float
       Median of the background.
    sigback : float
       Robust standard deviation of the background.
    """
    vals = backpix.copy()
    medback = np.nanmedian(vals)
    sigback = dln.mad(vals)
    lastmedback = 1e30
    lastsigback = 1e30
    done = False
    # Outlier rejection
    count = 0
    while (done==False):
        gdback, = np.where(vals < (medback+3*sigback))
        vals = vals[gdback]
        medback = np.nanmedian(vals)
        sigback = dln.mad(vals)
        if sigback <= 0.0:
            sigback = np.std(vals)
        if np.abs(medback-lastmedback) < 0.01*lastmedback and \
           np.abs(sigback-lastsigback) < 0.01*lastsigback:
            done = True
        if count>10: done = True
        lastmedback = medback
        lastsigback = sigback
        count += 1
    return medback,sigback

def trace(im,nbin=50,minsigheight=3,minheight=None,hratio2=0.97,
          neifluxratio=0.3,mincol=0.5,verbose=False):
    """
    Find traces in the image.  The dispersion dimension is assumed
    to be along the X-axis.

    This runs `traceim`, `tracematch` and `tracegauss`, and drops traces
    with too few column blocks.

    Parameters
    ----------
    im : numpy.ndarray
       2-D image to find the traces in.
    nbin : int, optional
       Number of columns to bin to find peaks.  Default is 50.
    minsigheight : float, optional
       Height threshold for the trace peaks based on standard deviation
       in the background pixels.  Default is 3.
    minheight : float, optional
       Absolute height threshold for the trace peaks.  Default is to use
       `minsigheight`.
    hratio2 : float, optional
       Maximum ratio of the height two pixels away to the peak height.
       Default is 0.97.
    neifluxratio : float, optional
       Maximum fractional difference between the peak flux in neighboring
       column blocks.  Default is 0.3.
    mincol : float or int, optional
       Minimum number of column blocks needed to keep a trace.  Values
       <= 1.0 are fractions of the total number of column blocks.
       Default is 0.5.
    verbose : bool, optional
       Verbose output to the screen.  Default is False.

    Returns
    -------
    tracelist : list of dict
       List of trace dictionaries (see `tracematch` and `tracegauss`),
       sorted by median Y ("ymed").  Empty if no traces are left.

    Examples
    --------
    >>> tracelist = trace(im)
    """
    out = traceim(im,nbin=nbin,minsigheight=minsigheight,minheight=minheight,
                  hratio2=hratio2,neifluxratio=neifluxratio,verbose=verbose)
    xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex = out
    tracelist = tracematch(xmed,medim,smedim,peaks,pmask,xpind,ypind,xindex,
                           neifluxratio=neifluxratio,verbose=verbose)
    nxb = medim.shape[1]
    if mincol <= 1.0:
        mincolblocks = int(mincol*nxb)
    else:
        mincolblocks = int(mincol)
    tracelist = [tr for tr in tracelist if tr['ncol']>mincolblocks]
    if len(tracelist)==0:
        if verbose: print('No traces left')
        return []
    tracelist = tracegauss(medim,tracelist)
    for tr in tracelist:
        tr['ymed'] = np.median(tr['yvalues'])
    tracelist.sort(key=lambda t:t['ymed'])
    return tracelist

def _trace_legacy(im,nbin=50,minsigheight=3,minheight=None,hratio2=0.97,
                  neifluxratio=0.3,mincol=0.5,verbose=False):
    """
    Find traces in the image (old all-in-one version, kept for reference).

    The dispersion dimension is assumed to be along the X-axis.  This is
    the original single-function form of `trace`, with extra experimental
    profile-modeling code at the end.  It is not used; it calls
    ``gauss.gpars`` with an old two-argument signature, so it fails at that
    step.

    Parameters
    ----------
    im : numpy.ndarray
       2-D image to find the traces in.
    nbin : int, optional
       Number of columns to bin to find peaks.  Default is 50.
    minsigheight : float, optional
       Height threshold for the trace peaks based on standard deviation
       in the background pixels (median filtered).  Default is 3.
    minheight : float, optional
       Absolute height threshold for the trace peaks.  Default is to
       use `minsigheight`.
    hratio2 : float, optional
       Maximum ratio of the height two pixels away to the peak height in
       the spatial profile.  Default is 0.97.
    neifluxratio : float, optional
       Maximum fractional difference between the peak flux in one column
       block and the next column block.  Default is 0.3.
    mincol : float or int, optional
       Minimum number of column blocks required to keep a trace.
       Values <= 1.0 are fractions of the total number of column blocks.
       Default is 0.5.
    verbose : bool, optional
       Verbose output to the screen.  Default is False.

    Returns
    -------
    tracelist : list of dict
       List of traces and their information, sorted by median Y.

    Raises
    ------
    ValueError
       If any of the threshold parameters are out of range.
    """
    
    if minsigheight < 0:
        raise ValueError('minsigheight must be positive')
    if minheight is not None and minheight < 0:
        raise ValueError('minheight must be positive')    
    if hratio2 < 0.1 or hratio2 > 0.99:
        raise ValueError('hratio2 must be >0.1 and <0.9')
    if neifluxratio < 0 or neifluxratio > 0.9:
        raise ValueError('neifluxratio must be >0.0 and <0.9')

    # How to set the height threshold so it will work properly in the two
    # limiting cases?
    # 1) Few traces, most pixels are dominated by background
    # 2) Lots of traces, most pixels are dominated by the traces.
    # Also, the trace flux can be weaker at the edges.
    # We use our regular criteria to find good peaks (without any
    # threshold).  This already limits the pixels quite a bit.
    # Then we grow these to exclude pixels near the traces.
    # Those pixels not "excludes" are assumed to be "background"
    # pixels and used to determine the median and standard deviation
    # of the background.  The height threshold is then determined
    # from the these two values, i.e.
    # height_thresh = medback + nsig * sigback
    
    # This assumes that the dispersion direction is along the X-axis
    #  Y-axis is spatial dimension
    ny,nx = im.shape
    y,x = np.arange(ny),np.arange(nx)
    # Median filter in nbin column blocks all in one shot
    medim1 = dln.rebin(im,binsize=[1,nbin],med=True)
    smedim1 = uniform_filter(medim1,[3,1])  # average slightly in Y-direction
    xmed1 = dln.rebin(x,binsize=nbin,med=True)
    # half-steps
    medim2 = dln.rebin(im[:,nbin//2:],binsize=[1,nbin],med=True)
    smedim2 = uniform_filter(medim2,[3,1])  # average slightly in Y-direction
    xmed2 = dln.rebin(x[nbin//2:],binsize=nbin,med=True)
    # Splice them together
    medim = dln.splice(medim1,medim2,axis=1)
    smedim = dln.splice(smedim1,smedim2,axis=1)    
    xmed = dln.splice(xmed1,xmed2,axis=0)
    nxb = medim.shape[1]
    # the smedim is smoothly slightly in Y and will change the profile
    # use medim to fit the Gaussians
    
    # Compare flux values to neighboring spatial pixels
    #  and two pixels away
    # Shift and mask wrapped values with NaN
    rollyp2 = dln.roll(smedim,2,axis=0)
    rollyp1 = dln.roll(smedim,1,axis=0)
    rollyn1 = dln.roll(smedim,-1,axis=0)
    rollyn2 = dln.roll(smedim,-2,axis=0)
    rollxp1 = dln.roll(smedim,1,axis=1)
    rollxn1 = dln.roll(smedim,-1,axis=1)
    if minheight is not None:
        height_thresh = minheight
    else:
        height_thresh = 0.0
    peaks = ( (((smedim >= rollyn1) & (smedim > rollyp1)) |
               ((smedim > rollyn1) & (smedim >= rollyp1))) &
              (rollyp2 < hratio2*smedim) & (rollyn2 < hratio2*smedim) &
	      (smedim > height_thresh))
    
    # Now require trace heights to be within ~30% of at least one neighboring
    #   median-filtered column block
    peaksht = ((np.abs(smedim[peaks]-rollxp1[peaks])/smedim[peaks] < neifluxratio) |
              (np.abs(smedim[peaks]-rollxn1[peaks])/smedim[peaks] < neifluxratio))
    ind = np.where(peaks.ravel())[0][peaksht]
    ypind,xpind = np.unravel_index(ind,peaks.shape)
    xindex = dln.create_index(xpind)
    
    # Boolean mask image for the trace peak pixels
    pmask = np.zeros(smedim.shape,bool)
    pmask[ypind,xpind] = True
    
    # Compute height threshold from the background pixels
    #  need the traces already to do this
    if minheight is None:
        # Grow peak mask by 7 pixels in spatial and 5 in dispersion direction
        #  the rest of the pixels are background
        exclude_mask = convolve2d(pmask,np.ones((7,5)),mode='same')
        backmask = (exclude_mask < 0.5)
        backpix = smedim[backmask]
        medback,sigback = backvals(backpix)
        # Use the final background values to set the height threshold
        height_thresh = medback + minsigheight * sigback
        if verbose: print('height threshold',height_thresh)
        # Impose this on the peak mask
        #oldpmask = pmask
        #pmask = (smedim*pmask > height_thresh)
        #ypind,xpind = np.where(pmask)
        oldpmask = pmask
        ypind,xpind = np.where((smedim*pmask > height_thresh))
        # Create the X-values index of peaks
        xindex = dln.create_index(xpind)
        
    # Now match up the traces across column blocks
    # Loop over the column blocks and either connect a peak
    # to an existing trace or start a new trace
    # only connect traces that haven't been "lost"
    tracelist = []
    # Looping over unique column blocks, not every one might be represented
    for i in range(len(xindex['value'])):
        ind = xindex['index'][xindex['lo'][i]:xindex['hi'][i]+1]
        nind = len(ind)
        xind = xpind[ind]
        yind = ypind[ind]
        yind.sort()    # sort y-values
        xb = xind[0]   # this column block index        

        # Deal with neighbors
        #  we shouldn't have any neighbors in Y
        if len(ind)>1:
            diff = dln.slope(np.array(yind))
            bd, = np.where(diff == 1)
            if len(bd)>0:
                torem = []
                for j in range(len(bd)):
                    lo = bd[j]
                    hi = lo+1
                    if medim[yind[lo],xb] >= medim[yind[hi],xb]:
                        torem.append(hi)
                    else:
                        torem.append(lo)
                yind = np.delete(yind,np.array(torem))
                xind = np.delete(xind,np.array(torem))            
                nind = len(yind)

        if verbose: print(i,xb,len(xind),'peaks')
        # Adding traces
        #   Loop through all of the existing traces and try to match them
        #   to new ones in this row
        tymatches = []
        for j in range(len(tracelist)):
            itrace = tracelist[j]
            y1 = itrace['yvalues'][-1]
            x1 = itrace['xbvalues'][-1]
            deltax = xb-x1
            # Only connect traces that haven't been lost
            if deltax<3:
                # Check the pmask boolean image to see if it connects
                ymatch = None
                if pmask[y1,xb]:
                    ymatch = y1
                elif pmask[y1-1,xb]:
                    ymatch = y1-1                       
                elif pmask[y1+1,xb]:
                    ymatch = y1+1

                if ymatch is not None:
                    itrace['yvalues'].append(ymatch)
                    itrace['xbvalues'].append(xb)
                    itrace['xvalues'].append(xmed[xb])
                    itrace['heights'].append(smedim[ymatch,xb])
                    itrace['ncol'] += 1                    
                    tymatches.append(ymatch)
                    if verbose: print(' Trace '+str(j)+' Y='+str(ymatch)+' matched')
                else:
                    # Lost
                    if not itrace['lost']:
                        itrace['lost'] = True
                        if verbose: print(' Trace '+str(j)+' LOST')
            # Lost, separation too large
            else:
                # Lost
                if not itrace['lost']:
                    itrace['lost'] = True
                    if verbose: print(' Trace '+str(j)+' LOST')        
        # Add new traces
        # Remove the ones that matched
        yleft = yind.copy()
        if len(tymatches)>0:
            ind1,ind2 = dln.match(yind,tymatches)
            nmatch = len(ind1)
            if nmatch>0 and nmatch<len(yind):
                yleft = np.delete(yleft,ind1)
            else:
                yleft = []
        # Add the ones that are left
        if len(yleft)>0:
            if verbose: print(' Adding '+str(len(yleft))+' new traces')
        for j in range(len(yleft)):
            # Skip traces too low or high
            if yleft[j]<2 or yleft[j]>(ny-3):
                continue
            itrace = {'index':0,'ncol':0,'yvalues':[],'xbvalues':[],'xvalues':[],'heights':[],
                      'lost':False}
            itrace['index'] = len(tracelist)+1
            itrace['ncol'] = 1
            itrace['nbin'] = nbin  # save the binning information            
            itrace['yvalues'].append(yleft[j])
            itrace['xbvalues'].append(xb)
            itrace['xvalues'].append(xmed[xb])                
            itrace['heights'].append(smedim[yleft[j],xb])
            tracelist.append(itrace)
            if verbose: print(' Adding Y='+str(yleft[j]))
            
    # For each trace, check if it continues at the end, but below the nominal height threshold
    for i in range(len(tracelist)):
        itrace = tracelist[i]
        # Check lower X-values
        flag = 0
        nnew = 0
        x1 = itrace['xbvalues'][0]
        y1 = itrace['yvalues'][0]
        if x1==0 or x1==(nxb-1): continue  # at edge already
        while (flag==0):
            # Check peaks, heights must be within 30% of the height of the last one
            doesconnect = peaks[y1-1:y1+2,x1-1] & (np.abs(smedim[y1-1:y1+2,x1-1]-smedim[y1,x1])/smedim[y1,x1] < neifluxratio)
            if np.sum(doesconnect)>0:
                newx = x1-1
                if doesconnect[1]==True:
                    newy = y1
                elif doesconnect[0]==True:
                    newy = y1-1
                else:
                    newy = y1+1
                # Add new column to the trace (to beginning)
                itrace['yvalues'].insert(0,newy)
                itrace['xbvalues'].insert(0,newx)
                itrace['xvalues'].insert(0,xmed[newx])
                itrace['heights'].insert(0,smedim[newy,newx])
                itrace['ncol'] += 1
                if verbose:
                    print(' Trace '+str(i)+' Adding X='+str(newx)+' Y='+str(newy))
                # Update x1/y1
                x1 = newx
                y1 = newy
                # If at edge, stop                
                if newx==0 or newx==(nxb-1): flag = 1
                nnew += 1
            # No match
            else:
                flag = 1
        # Stuff it back in
        tracelist[i] = itrace
        
        # Check higher X-values
        flag = 0
        nnew = 0
        x1 = itrace['xbvalues'][-1]
        y1 = itrace['yvalues'][-1]
        if x1==0 or x1==(nxb-1): continue  # at edge already
        while (flag==0):
            # Check peaks, heights must be within 30% of the height of the last one
            doesconnect = peaks[y1-1:y1+2,x1+1] & (np.abs(smedim[y1-1:y1+2,x1+1]-smedim[y1,x1])/smedim[y1,x1] < neifluxratio)
            if np.sum(doesconnect)>0:
                newx = x1+1
                if doesconnect[1]==True:
                    newy = y1
                elif doesconnect[0]==True:
                    newy = y1-1
                else:
                    newy = y1+1
                # Add new column to the trace
                itrace['yvalues'].append(newy)
                itrace['xbvalues'].append(newx)
                itrace['xvalues'].append(xmed[newx])
                itrace['heights'].append(smedim[newy,newx])
                itrace['ncol'] += 1
                if verbose:
                    print(' Trace '+str(i)+' Adding X='+str(newx)+' Y='+str(newy))
                # Update x1/y1
                x1 = newx
                y1 = newy
                # If at edge, stop                
                if newx==0 or newx==(nxb-1): flag = 1
                nnew += 1
            # No match
            else:
                flag = 1      
        # Stuff it back in
        tracelist[i] = itrace
        
    # Impose minimum number of column blocks
    if mincol <= 1.0:
        mincolblocks = int(mincol*nxb)
    else:
        mincolblocks = int(mincol)
    tracelist = [tr for tr in tracelist if tr['ncol']>mincolblocks]
    if len(tracelist)==0:
        print('No traces left')
        return []
    
    # Calculate Gaussian parameters
    nprofiles = np.sum([tr['ncol'] for tr in tracelist])
    profiles = np.zeros((nprofiles,9),float) + np.nan  # all bad to start
    xprofiles = np.zeros((nprofiles,9),int)
    trindex = np.zeros(nprofiles,int)
    count = 0
    for t,tr in enumerate(tracelist):
        for i in range(tr['ncol']):
            if tr['yvalues'][i]<4:        # at bottom edge
                lo = 4-tr['yvalues'][i]
                yp = np.zeros(9,float)+np.nan
                yp[lo:] = medim[:tr['yvalues'][i]+5,tr['xbvalues'][i]]                
            elif tr['yvalues'][i]>(ny-5):   # at top edge
                hi = 9-(ny-tr['yvalues'][i])+1
                yp = np.zeros(9,float)+np.nan
                yp[:hi] = medim[tr['yvalues'][i]-4:,tr['xbvalues'][i]]
            else:
                lo = tr['yvalues'][i]-4
                hi = tr['yvalues'][i]+5
                yp = medim[lo:hi,tr['xbvalues'][i]]
            profiles[count,:] = yp
            xp = np.arange(9)+tr['yvalues'][i]-4            
            xprofiles[count,:] = xp
            trindex[count] = t
            count += 1
            
    #return xp,medim
    #return xprofiles,profiles
            
    # Get Gaussian parameters for all profiles at once
    pars = gauss.gpars(xprofiles,profiles)  # NOTE: old 2-argument signature; legacy, unused
    # Stuff the Gaussian parameters into the list
    count = 0
    for tr in tracelist:
        tr['gyheight'] = np.zeros(tr['ncol'],float)
        tr['gycenter'] = np.zeros(tr['ncol'],float)
        tr['gysigma'] = np.zeros(tr['ncol'],float)
        for i in range(tr['ncol']):
            tr['gyheight'][i] = pars[count,0]
            tr['gycenter'][i] = pars[count,1]
            tr['gysigma'][i] = pars[count,2]
            count += 1
        
    # Fit trace coefficients
    for tr in tracelist:
        tr['tcoef'] = None
        tr['xmin'] = np.min(tr['xvalues'])-nbin//2
        tr['xmax'] = np.max(tr['xvalues'])+nbin//2
        xt = np.array(tr['xvalues'])
        # Trace Y-position
        yt = tr['gycenter']
        norder = 3
        coef = np.polyfit(xt,yt,norder)
        resid = yt-np.polyval(coef,xt)
        std = np.std(resid)
        # Check if we need to go to 4th order
        if std>0.1:
            norder = 4
            coef = np.polyfit(xt,yt,norder)
            resid = yt-np.polyval(coef,xt)
            std = np.std(resid)
        # Check if we need to go to 5th order
        if std>0.1:
            norder = 5
            coef = np.polyfit(xt,yt,norder)
            resid = yt-np.polyval(coef,xt)
            std = np.std(resid)
        tr['tcoef'] = coef
        tr['tstd'] = std
        # Fit Gaussian sigma as well
        syt = tr['gysigma']
        norder = 2
        coef = np.polyfit(xt,syt,norder)
        resid = syt-np.polyval(coef,xt)
        std = np.std(resid)
        # Check if we need to go to 3rd order
        if std>0.05:
            norder = 3
            coef = np.polyfit(xt,syt,norder)
            resid = syt-np.polyval(coef,xt)
            std = np.std(resid)
        # Check if we need to go to 4th order
        if std>0.05:
            norder = 4
            coef = np.polyfit(xt,syt,norder)
            resid = syt-np.polyval(coef,xt)
            std = np.std(resid)
        tr['sigcoef'] = coef
        tr['sigstd'] = std

    # -resample each column onto the integer rows
    # -can fit polynomial to each row, just like Horne/Marshall method
    # -to make the model, get the values on the integer rows, and then
    #  resample onto the correct shifted values

    for t,tr in enumerate(tracelist):
        profiles = np.zeros((tr['ncol'],9),float)+np.nan
        xprofiles = np.zeros((tr['ncol'],9),float)
        dxprofiles = np.zeros((tr['ncol'],9),float)
        xprofile = np.arange(-4,5)
        yprofile = np.zeros((tr['ncol'],9),float)
        for i in range(tr['ncol']):
            if tr['yvalues'][i]<4:        # at bottom edge
                lo = 4-tr['yvalues'][i]
                yp = np.zeros(9,float)+np.nan
                yp[lo:] = medim[:tr['yvalues'][i]+5,tr['xbvalues'][i]]                
            elif tr['yvalues'][i]>(ny-5):   # at top edge
                hi = 9-(ny-tr['yvalues'][i])+1
                yp = np.zeros(9,float)+np.nan
                yp[:hi] = medim[tr['yvalues'][i]-4:,tr['xbvalues'][i]]
            else:
                lo = tr['yvalues'][i]-4
                hi = tr['yvalues'][i]+5
                yp = medim[lo:hi,tr['xbvalues'][i]]
            profiles[i,:] = yp
            xp = np.arange(9)+tr['yvalues'][i]-4
            xprofiles[i,:] = xp            
            dxp = xp-np.polyval(tr['tcoef'],tr['xvalues'][i])
            dxprofiles[i,:] = dxp
            good = np.isfinite(yp)
            yout = dln.interp(dxp[good],yp[good],xprofile,kind='quadratic',extrapolate=False)
            yprofile[i,:] = yout/np.nansum(yout)

        # Fit each row
        coefarr = np.zeros((9,3),float)
        for i in range(9):
            good = np.isfinite(yprofile[:,i])
            if np.sum(good)>0.5*tr['ncol']:
                x = np.array(tr['xvalues'])[good]
                y = yprofile[good,i]
                coef1 = np.polyfit(x,y,1)
                model1 = np.polyval(coef1,x)
                rms1 = np.sqrt(np.mean((y-model1)**2))
                chisq1 = np.sum((y-model1)**2)
                lnl1 = -0.5*np.sum((y-model1)**2)-np.pi*len(y)
                bic1 = 2*np.log(len(y))-2*lnl1
                coef2 = np.polyfit(x,y,2)
                model2 = np.polyval(coef2,x)
                rms2 = np.sqrt(np.mean((y-model2)**2))
                chisq2 = np.sum((y-model2)**2)
                lnl2 = -0.5*np.sum((y-model2)**2)-np.pi*len(y)
                bic2 = 3*np.log(len(y))-2*lnl2
                coef3 = np.polyfit(x,y,3)
                model3 = np.polyval(coef3,x)
                rms3 = np.sqrt(np.mean((y-model3)**2))
                chisq3 = np.sum((y-model2)**2)                
                lnl3 = -0.5*np.sum((y-model3)**2)-np.pi*len(y)
                bic3 = 4*np.log(len(y))-2*lnl3
                coef4 = np.polyfit(x,y,4)
                model4 = np.polyval(coef4,x)
                rms4 = np.sqrt(np.mean((y-model4)**2))
                chisq4 = np.sum((y-model4)**2)                
                lnl4 = -0.5*np.sum((y-model4)**2)-np.pi*len(y)
                bic4 = 5*np.log(len(y))-2*lnl4
                coef5 = np.polyfit(x,y,5)
                model5 = np.polyval(coef5,x)
                rms5 = np.sqrt(np.mean((y-model5)**2))
                chisq5 = np.sum((y-model5)**2)
                lnl5 = -0.5*np.sum((y-model5)**2)-np.pi*len(y)
                bic5 = 6*np.log(len(y))-2*lnl5

                #medy = median_filter(y,7)

                # Maybe use Bayesian Information Criterion (BIC)
                # to decide which order to use
                # BIC = k*ln(n) - 2*ln(L)
                # k = number of model parameters
                # n = number of data points
                # L = the maximized value of the likelihood function of the model
                #   = -0.5*chisq - 0.5*Sum(2*pi*sigma_i**2)

                from sklearn.preprocessing import PolynomialFeatures
                import statsmodels.api as sm

                model = sm.OLS(y,x).fit()
                
                from dlnpyutils import plotting as pl
                pass  # (debug stop removed; legacy experimental code)

            
    # Fit empirical correction terms
    for i,tr in enumerate(tracelist):
        ind, = np.where(trindex == i)
        xp1 = np.array(tr['xvalues']).reshape(-1,1) + np.zeros(9)
        yp1 = xprofiles[ind,:]
        flx1 = profiles[ind,:]
        # we should use the polynomial values
        gfit = np.zeros(xp1.shape,float)
        for j in range(tr['ncol']):
            gp = [tr['gyheight'][j],tr['gycenter'][j],tr['gysigma'][j]]
            gfit[j,:] = dln.gaussian(yp1[j,:],*gp)
        ycenter = np.polyval(tr['tcoef'],tr['xvalues'])
        sigma = np.polyval(tr['sigcoef'],tr['xvalues'])
        hcoef = np.polyfit(tr['xvalues'],tr['gyheight'],3)
        height = np.polyval(hcoef,tr['xvalues'])
        #height = 1/(sigma*np.sqrt(2*np.pi))
        tot1 = np.sum(flx1,axis=1)
        yp2 = yp1-ycenter.reshape(-1,1)
        yp3 = yp2 / sigma.reshape(-1,1)
        flx2 = flx1 / height.reshape(-1,1)
        flx2 = flx1 / tot1.reshape(-1,1)        

        from scipy.stats import binned_statistic,binned_statistic_2d
        ybins = np.arange(-4.0,4.5,0.5)
        ymn,yedge,binnumber = binned_statistic(yp2.ravel(),flx2.ravel(),bins=ybins,statistic='mean')
        # use least squares to get slope and zero-point in each Y-bin
        # slope = Sum((xi-xmean)*(yi-ymean))/Sum((xi-xmean)^2)
        # zpterm = ymean - slope*xmean
        xmn,yedge,binnumber = binned_statistic(yp2.ravel(),xp1.ravel(),bins=ybins,statistic='mean')
        c0 = np.zeros(len(ybins))
        c1 = np.zeros(len(ybins))
        for k in range(len(ybins)):
            ind, = np.where(binnumber==k)
            x1 = xp1.ravel()[ind]
            y1 = flx2.ravel()[ind]
            xmn = np.mean(x1)
            ymn = np.mean(y1)
            slp = np.sum((x1-xmn)*(y1-ymn))/np.sum((x1-xmn)**2)
            zp = ymn-slp*xmn
            c0[k] = zp
            c1[k] = slp

        model = c0.reshape(-1,1) + x*c1.reshape(-1,1)
        
        from dlnpyutils import plotting as pl
        #pl.scatter(xp1,yp2,flx2)
        #pl.scatter(yp2,flx2,xp1)
        #pl.scatter(xp1,yp2,flx1/gfit)
        #pl.scatter(yp2,flx1/gfit,xp1)
        
        pass  # (debug stop removed; legacy experimental code)


        
    # Should we check for overlap of traces?
        
    # Add YMED and sort
    for i in range(len(tracelist)):
        itrace = tracelist[i]
        itrace['ymed'] = np.median(itrace['yvalues'])
        tracelist[i] = itrace
    # Sort them
    tracelist.sort(key=lambda t:t['ymed'])
        
    return tracelist
