# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import itertools


# numpy/lib/_iotools.py
def _decode_line(line, encoding=None):
    """Decode bytes from binary input streams."""
    if type(line) is bytes:
        if encoding is None:
            encoding = "latin1"
        line = line.decode(encoding)

    return line


def _is_string_like(obj):
    """Check whether obj behaves like a string."""
    try:
        obj + ""
    except (TypeError, ValueError):
        return False
    return True


def _is_bytes_like(obj):
    """Check whether obj behaves like a bytes object."""
    try:
        obj + b""
    except (TypeError, ValueError):
        return False
    return True


def has_nested_fields(ndtype):
    """Returns whether one or several fields of a dtype are nested."""
    return any(ndtype[name].names is not None for name in ndtype.names or ())


class LineSplitter:
    """Object to split a string at a given delimiter or at given places."""

    def autostrip(self, method):
        """Wrapper to strip each member of the output of `method`."""
        return lambda input: [_.strip() for _ in method(input)]

    def __init__(self, delimiter=None, comments="#", autostrip=True, encoding=None):
        delimiter = _decode_line(delimiter)
        comments = _decode_line(comments)

        self.comments = comments

        # Delimiter is a character
        if (delimiter is None) or isinstance(delimiter, str):
            delimiter = delimiter or None
            _handyman = self._delimited_splitter
        # Delimiter is a list of field widths
        elif hasattr(delimiter, "__iter__"):
            _handyman = self._variablewidth_splitter
            idx = itertools.accumulate(delimiter, initial=0)
            delimiter = [slice(i, j) for (i, j) in itertools.pairwise(idx)]
        # Delimiter is a single integer
        elif int(delimiter):
            (_handyman, delimiter) = (self._fixedwidth_splitter, int(delimiter))
        else:
            (_handyman, delimiter) = (self._delimited_splitter, None)
        self.delimiter = delimiter
        if autostrip:
            self._handyman = self.autostrip(_handyman)
        else:
            self._handyman = _handyman
        self.encoding = encoding

    def _delimited_splitter(self, line):
        """Chop off comments, strip, and split at delimiter."""
        if self.comments is not None:
            line = line.split(self.comments)[0]
        line = line.strip(" \r\n")
        if not line:
            return []
        return line.split(self.delimiter)

    def _fixedwidth_splitter(self, line):
        if self.comments is not None:
            line = line.split(self.comments)[0]
        line = line.strip("\r\n")
        if not line:
            return []
        fixed = self.delimiter
        slices = [slice(i, i + fixed) for i in range(0, len(line), fixed)]
        return [line[s] for s in slices]

    def _variablewidth_splitter(self, line):
        if self.comments is not None:
            line = line.split(self.comments)[0]
        if not line:
            return []
        slices = self.delimiter
        return [line[s] for s in slices]

    def __call__(self, line):
        return self._handyman(_decode_line(line, self.encoding))


class NameValidator:
    """Object to validate a list of strings to use as field names."""

    defaultexcludelist = "return", "file", "print"
    defaultdeletechars = frozenset(r"""~!@#$%^&*()-=+~\|]}[{';: /?.>,<""")

    def __init__(
        self, excludelist=None, deletechars=None, case_sensitive=None, replace_space="_"
    ):
        # Process the exclusion list ..
        if excludelist is None:
            excludelist = []
        excludelist.extend(self.defaultexcludelist)
        self.excludelist = excludelist
        # Process the list of characters to delete
        if deletechars is None:
            delete = set(self.defaultdeletechars)
        else:
            delete = set(deletechars)
        delete.add('"')
        self.deletechars = delete
        # Process the case option .....
        if (case_sensitive is None) or (case_sensitive is True):
            self.case_converter = lambda x: x
        elif (case_sensitive is False) or case_sensitive.startswith("u"):
            self.case_converter = lambda x: x.upper()
        elif case_sensitive.startswith("l"):
            self.case_converter = lambda x: x.lower()
        else:
            msg = f"unrecognized case_sensitive value {case_sensitive}."
            raise ValueError(msg)

        self.replace_space = replace_space

    def validate(self, names, defaultfmt="f%i", nbfields=None):
        """Validate a list of strings as field names for a structured array."""
        # Initial checks ..............
        if names is None:
            if nbfields is None:
                return None
            names = []
        if isinstance(names, str):
            names = [
                names,
            ]
        if nbfields is not None:
            nbnames = len(names)
            if nbnames < nbfields:
                names = list(names) + [""] * (nbfields - nbnames)
            elif nbnames > nbfields:
                names = names[:nbfields]
        # Set some shortcuts ...........
        deletechars = self.deletechars
        excludelist = self.excludelist
        case_converter = self.case_converter
        replace_space = self.replace_space
        # Initializes some variables ...
        validatednames = []
        seen = {}
        nbempty = 0

        for item in names:
            item = case_converter(item).strip()
            if replace_space:
                item = item.replace(" ", replace_space)
            item = "".join([c for c in item if c not in deletechars])
            if item == "":
                item = defaultfmt % nbempty
                while item in names:
                    nbempty += 1
                    item = defaultfmt % nbempty
                nbempty += 1
            elif item in excludelist:
                item += "_"
            cnt = seen.get(item, 0)
            if cnt > 0:
                validatednames.append(item + "_%d" % cnt)
            else:
                validatednames.append(item)
            seen[item] = cnt + 1
        return tuple(validatednames)

    def __call__(self, names, defaultfmt="f%i", nbfields=None):
        return self.validate(names, defaultfmt=defaultfmt, nbfields=nbfields)


def str2bool(value):
    """Tries to transform a string supposed to represent a boolean to a boolean."""
    value = value.upper()
    if value == "TRUE":
        return True
    elif value == "FALSE":
        return False
    else:
        raise ValueError("Invalid boolean")


class ConverterError(Exception):
    """Exception raised when an error occurs in a converter for string values."""

    pass


class ConverterLockError(ConverterError):
    """Exception raised when an attempt is made to upgrade a locked converter."""

    pass


class ConversionWarning(UserWarning):
    """Warning issued when a string converter has a problem."""

    pass
