function value = mrsuite_cast(value, cls, sz, name)
% MRSUITE_CAST  The class and size conversion of a MATLAB arguments block.
%
%   value = mrsuite_cast(value, cls, sz, name)
%
% cls is the declared class ('' for none), sz the declared size with NaN for ':' ([] for
% none), name the argument's name for the error. As MATLAB does: a numeric, logical or
% char value converts to a declared numeric class, a numeric one to logical, a cellstr to
% char, an empty default to an empty struct; a scalar expands to a fully fixed size and a vector turns
% to the row or column a (1,:) or (:,1) asks for; anything else of the wrong class or
% size is an error.
%
% Part of MRSuite's Octave compatibility shims, for mrsuite.octave.arguments.
    if ~isempty(cls)
        switch cls
            case {'double', 'single', 'int8', 'int16', 'int32', 'int64', ...
                  'uint8', 'uint16', 'uint32', 'uint64'}
                if isnumeric(value) || islogical(value) || ischar(value)
                    value = cast(value, cls);
                else
                    error('%s must be %s', name, cls);
                end
            case 'logical'
                if isnumeric(value)
                    value = logical(value);
                elseif ~islogical(value)
                    error('%s must be logical', name);
                end
            case 'char'
                if iscellstr(value)
                    value = char(value);
                elseif ~ischar(value)
                    error('%s must be text', name);
                end
            case 'string'
                if ~ischar(value) && ~iscellstr(value)
                    error('%s must be text', name);
                end
            case 'struct'
                if isnumeric(value) && isempty(value)
                    value = struct([]);
                elseif ~isstruct(value)
                    error('%s must be a struct', name);
                end
            otherwise
                if ~isa(value, cls)
                    error('%s must be a %s', name, cls);
                end
        end
    end
    if ~isempty(sz) && ~ischar(value)
        fixed = ~isnan(sz);
        if all(fixed) && isscalar(value) && prod(sz) > 1
            value = repmat(value, sz);
        elseif numel(sz) == 2 && sum(fixed) == 1 && sz(fixed) == 1 && isvector(value)
            if fixed(1), value = reshape(value, 1, []); else, value = reshape(value, [], 1); end
        elseif ndims(value) == numel(sz) && any(size(value)(fixed) ~= sz(fixed))
            error('%s must be of size %s', name, mat2str(sz));
        end
    end
end
