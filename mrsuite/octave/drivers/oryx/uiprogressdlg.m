function d = uiprogressdlg(varargin)
% UIPROGRESSDLG  Stand-in for MATLAB's uiprogressdlg (R2018a), without a window.
%
%   d = uiprogressdlg(fig, 'Title', t, 'Message', m, ...)
%
% MATLAB draws a progress dialog in the uifigure FIG and returns its ProgressDialog, and
% only in a visible window. Headless, this returns an object with the same properties
% (mrsuite_progress_dialog), which the toolbox sets, reads and deletes; FIG is ignored and
% nothing is drawn.
%
% MRSuite's driver code for Oryx, which reports its stages through it, on the path under
% every runtime.

    d = mrsuite_progress_dialog(varargin{2:end});
end
