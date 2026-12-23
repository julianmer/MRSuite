function varargout = input(prompt, varargin)
% INPUT  Stand-in for Octave's input: nobody is there to answer a toolbox's prompt.
%   x = input(prompt)          the next answer mrsuite_answering gave, else stops with
%   s = input(prompt, 's')     MRSuite:prompt
% Under oct2py, Octave's own input reads the answer from Python, which MRSuite answers with
% an error for Octave to evaluate (sessions.Unprompted); a prompt for text takes that answer
% as the text and goes on with it (Gannet's ON or OFF), so the prompt stops here instead.
% A class folder, as octave_kernel's @input (which marks the prompt for oct2py) is one: a
% class constructor comes before any plain function, and this folder is before that one.
    global mrsuite_answers
    if ~isempty(mrsuite_answers)
        varargout{1} = mrsuite_answers{1};
        mrsuite_answers(1) = [];
        return
    end
    error('MRSuite:prompt', ['Octave asked for input (%s): MRSuite cannot answer it; ' ...
          'give the argument the function asks about'], strtrim(prompt));
end
