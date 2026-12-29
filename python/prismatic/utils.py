"""Small numerical helpers used across Prismatic."""
import numpy as np

def weightedregression(x,y,w,axis=0,zero=False):
    """
    Perform weighted simple linear regression, optionally along an axis of 2D data.

    Fits ``y = m*x + b`` (or ``y = m*x`` if `zero` is True) using weights
    `w`.  The weights are normalized to sum to one over the points where
    both `x` and `y` are finite.  NaN values are ignored in the sums.  The
    residual scatter is estimated from the data and used for the
    uncertainties.

    Parameters
    ----------
    x : numpy.ndarray
       Independent variable, 1D or 2D.
    y : numpy.ndarray
       Dependent variable, same shape as `x`.
    w : numpy.ndarray
       Weights for each point, same shape as `x` (relative weights, they
       are normalized internally).
    axis : int, optional
       Axis along which to do the regression for 2D input.  Ignored (all
       points used) if `x` is 1D.  Default is 0.
    zero : bool, optional
       If True, force the intercept to zero and fit only ``y = m*x``.
       Default is False.

    Returns
    -------
    m : float or numpy.ndarray
       Slope.
    merr : float or numpy.ndarray
       Uncertainty in the slope.
    b : float or numpy.ndarray
       Intercept.  Only returned if `zero` is False.
    berr : float or numpy.ndarray
       Uncertainty in the intercept.  Only returned if `zero` is False.

    Examples
    --------
    >>> m, merr, b, berr = weightedregression(x, y, w)
    >>> m, merr = weightedregression(x, y, w, zero=True)
    """
    # zero means the intercept = 0, y = m*x
    
    if x.ndim==1:
        axis = None
    n = np.nansum(np.isfinite(x)*np.isfinite(y),axis=axis)

    # Relative weights
    #  only count x/y points that are not NaN
    totwt = np.nansum(w*np.isfinite(x)*np.isfinite(y),axis=axis)
    wt = w/totwt
            
    # Solve for intercept as well
    if zero==False:
        # Simple Linear Regression
        # https://en.wikipedia.org/wiki/Simple_linear_regression
        # y = m*x+b
        # m = (N*Sum(x*y)-Sum(x)*Sum(y))/(N*Sum(x^2)-Sum(x)^2)
        
        # Weighted version
        # https://stats.stackexchange.com/questions/12673/formula-for-weighted-simple-linear-regression
        # xwtmn = Sum(w*x)/Sum(w)
        # ywtmn = Sum(w*y)/Sum(w)
        # m = Sum(w*(x-xwtmn)*(y-ywtmn)) / Sum(w*(x-xwtmn)^2)
        # b = ywtmn - m*xwtmn

        # https://ms.mcmaster.ca/canty/teaching/stat3a03/Lectures7.pdf
        
        xwtmn = np.nansum(wt*x,axis=axis)
        ywtmn = np.nansum(wt*y,axis=axis)
        m = np.nansum(wt*(x-xwtmn)*(y-ywtmn),axis=axis) / np.nansum(wt*(x-xwtmn)**2,axis=axis)
        b = ywtmn - m*xwtmn

        # Uncertainties
        # var(m) = sig^2 / Sum(w*(x-xwtmn)^2)
        # var(b) = sig^2 * (1/Sum(w) + xwtmn^2/Sum(w*(x-xwtmn)^2))
        sig = np.sqrt( np.nansum(wt*(y-b-m*x)**2,axis=axis)/(n-2) )
        merr = np.sqrt( sig**2 / np.nansum(wt*(x-xwtmn)**2,axis=axis) )
        berr = np.sqrt( sig**2 * (1 + xwtmn**2/np.nansum(wt*(x-xwtmn)**2,axis=axis)) )
        
        return m,merr,b,berr

    # Intercept is zero
    else:
        # simple linear regression without the regression term (single regressor)
        # https://en.wikipedia.org/wiki/Simple_linear_regression
        m = np.nansum(wt*x*y,axis=axis)/np.nansum(wt*x**2,axis=axis)
        sig = np.sqrt( np.nansum(wt*(y-m*x)**2,axis=axis)/(n-1) )
        merr = np.sqrt( sig**2 / np.nansum(wt*x**2,axis=axis) )
        
        return m,merr
