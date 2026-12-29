"""
Placeholder for a generic spectral PSF class.

This module holds an early skeleton of a 2D spectral PSF object.  Most
methods are not implemented yet and return None.
"""
import os
import numpy as np

# How do I make this completely generalized, i.e.
# not assuming that the trace is "along" a certain axis

# what's the generalized way of making a path/curve in the x-y
# plane?  it's basically a set of (x,y) points

        
class SpectrumPSF():
    """
    Skeleton class for a 2D spectral point spread function (PSF).

    Parameters
    ----------
    mode : str, optional
       The PSF mode.  Only "optimal" is supported.  Default is "optimal".

    Attributes
    ----------
    mode : str
       The PSF mode.

    Notes
    -----
    This class is a placeholder.  Most methods are not implemented yet.
    """

    def __init__(self,mode='optimal'):
        """
        Initialize the PSF object.

        Parameters
        ----------
        mode : str, optional
           The PSF mode.  Only "optimal" is supported.  Default is "optimal".

        Returns
        -------
        None
           An unsupported mode makes the code return a ``ValueError`` instance
           instead of raising it (see Notes).

        Notes
        -----
        For an unsupported `mode` the code returns (not raises) a ValueError
        object, which makes Python raise a TypeError because ``__init__``
        must return None.
        """
        if mode not in ['optimal']:
            return ValueError('mode '+str(mode)+' not supported')
        self.mode = mode
        self._tracepars = None
        
    def __call__(self,pars=None):
        """
        Generate the PSF.

        Not implemented yet; the method does nothing and returns None.

        Parameters
        ----------
        pars : array_like, optional
           PSF parameters.  Default is None.
        """
        pass

        # Default is to return the entire model 2D PSF 
        
    def train(self,data):
        """
        Define the PSF using the input data and parameters.

        Not implemented yet; the method does nothing and returns None.

        Parameters
        ----------
        data : numpy.ndarray
           The data used to define the PSF.
        """
        pass

    def fit(self,data):
        """
        Fit the 2D PSF on an image.

        Not implemented yet; the method does nothing and returns None.

        Parameters
        ----------
        data : numpy.ndarray
           The 2D image to fit.
        """
        pass

    def trace(self,x=None):
        """
        Return the trace for the input x-range.

        Not implemented yet.  It only checks that the trace parameters are set.

        Parameters
        ----------
        x : array_like, optional
           The x-values at which to evaluate the trace.  Default is None.

        Raises
        ------
        ValueError
           If the trace parameters have not been set yet.
        """
        if self._tracepars is None:
            raise ValueError('Trace parameters not set yet')
        
    def model(self,x=None):
        """
        Return the 2D model for the input x-range.

        Not implemented yet; the method does nothing and returns None.

        Parameters
        ----------
        x : array_like, optional
           The x-values at which to compute the model.  Default is None.
        """
        pass
