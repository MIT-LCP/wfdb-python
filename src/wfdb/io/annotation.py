import copy
import os
import re
import sys

import numpy as np
import pandas as pd

from wfdb.io import _header, download, record, util
from wfdb.io._cloud import check_cloud_write, is_cloud_path, staged_cloud_write
from wfdb.io._coreio import _fsspec_open, warn_deprecated_pn_dir
from wfdb.io._deprecation import deprecated_legacy_name
from wfdb.io.archive import WFDBArchive, is_archive_path
from wfdb.io.header import _NUMBER


def _is_missing_label(value):
    """Return whether a label has no symbol or description."""
    return value is None or (
        isinstance(value, (float, np.floating)) and np.isnan(value)
    )


class Annotation:
    """The class representing WFDB annotations.

    Annotation objects can be created using the initializer, or by reading a
    WFDB annotation file with `rdann`.

    The attributes of the Annotation object give information about the
    annotation as specified by the WFDB specification:
    https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/encodings/annotation-files.md

    Call `show_annotation_labels()` to see the standard annotation codes. Any
    text used to label annotations that are not one of these codes should go in
    the 'aux_note' field rather than the 'sym' field.

    The current annotation values organized as such::

        AnnotationLabel(label_store (or subtype), symbol (or aux_note),
                        short_description, description)

    where the associated values are::

        ann_labels = [
            AnnotationLabel(0, " ", 'NOTANN', 'Not an actual annotation'),
            AnnotationLabel(1, "N", 'NORMAL', 'Normal beat'),
            AnnotationLabel(2, "L", 'LBBB', 'Left bundle branch block beat'),
            AnnotationLabel(3, "R", 'RBBB', 'Right bundle branch block beat'),
            AnnotationLabel(4, "a", 'ABERR', 'Aberrated atrial premature beat'),
            AnnotationLabel(5, "V", 'PVC', 'Premature ventricular contraction'),
            AnnotationLabel(6, "F", 'FUSION', 'Fusion of ventricular and normal beat'),
            AnnotationLabel(7, "J", 'NPC', 'Nodal (junctional) premature beat'),
            AnnotationLabel(8, "A", 'APC', 'Atrial premature contraction'),
            AnnotationLabel(
                9, "S", 'SVPB', 'Premature or ectopic supraventricular beat'
            ),
            AnnotationLabel(10, "E", 'VESC', 'Ventricular escape beat'),
            AnnotationLabel(11, "j", 'NESC', 'Nodal (junctional) escape beat'),
            AnnotationLabel(12, "/", 'PACE', 'Paced beat'),
            AnnotationLabel(13, "Q", 'UNKNOWN', 'Unclassifiable beat'),
            AnnotationLabel(14, "~", 'NOISE', 'Signal quality change'),
            AnnotationLabel(16, "|", 'ARFCT',  'Isolated QRS-like artifact'),
            AnnotationLabel(18, "s", 'STCH',  'ST change'),
            AnnotationLabel(19, "T", 'TCH',  'T-wave change'),
            AnnotationLabel(20, "*", 'SYSTOLE',  'Systole'),
            AnnotationLabel(21, "D", 'DIASTOLE',  'Diastole'),
            AnnotationLabel(22, '"', 'NOTE',  'Comment annotation'),
            AnnotationLabel(23, "=", 'MEASURE',  'Measurement annotation'),
            AnnotationLabel(24, "p", 'PWAVE',  'P-wave peak'),
            AnnotationLabel(25, "B", 'BBB',  'Left or right bundle branch block'),
            AnnotationLabel(26, "^", 'PACESP',  'Non-conducted pacer spike'),
            AnnotationLabel(27, "t", 'TWAVE',  'T-wave peak'),
            AnnotationLabel(28, "+", 'RHYTHM',  'Rhythm change'),
            AnnotationLabel(29, "u", 'UWAVE',  'U-wave peak'),
            AnnotationLabel(30, "?", 'LEARN',  'Learning'),
            AnnotationLabel(31, "!", 'FLWAV',  'Ventricular flutter wave'),
            AnnotationLabel(
                32, "[", 'VFON',  'Start of ventricular flutter/fibrillation'
            ),
            AnnotationLabel(
                33, "]", 'VFOFF',  'End of ventricular flutter/fibrillation'
            ),
            AnnotationLabel(34, "e", 'AESC',  'Atrial escape beat'),
            AnnotationLabel(35, "n", 'SVESC',  'Supraventricular escape beat'),
            AnnotationLabel(
                36, "@", 'LINK',  'Link to external data (aux_note contains URL)'
            ),
            AnnotationLabel(37, "x", 'NAPC',  'Non-conducted P-wave (blocked APB)'),
            AnnotationLabel(38, "f", 'PFUS',  'Fusion of paced and normal beat'),
            AnnotationLabel(39, "(", 'WFON',  'Waveform onset'),
            AnnotationLabel(40, ")", 'WFOFF',  'Waveform end'),
            AnnotationLabel(
                41, "r", 'RONT',  'R-on-T premature ventricular contraction'
            )
        ]

    The current annotation classes are organized as such::

        AnnotationClass(extension, description, human_reviewed)

    where the associated values are::

        ann_classes = [
            AnnotationClass('atr', 'Reference ECG annotations', True),
            AnnotationClass('blh', 'Human reviewed beat labels', True),
            AnnotationClass('blm', 'Machine beat labels', False),
            AnnotationClass('alh', 'Human reviewed alarms', True),
            AnnotationClass('alm', 'Machine alarms', False),
            AnnotationClass('qrsc', 'Human reviewed QRS detections', True),
            AnnotationClass('qrs', 'Machine QRS detections', False),
            AnnotationClass('bph', 'Human reviewed BP beat detections', True),
            AnnotationClass('bpm', 'Machine BP beat detections', False)
        ]

    Attributes
    ----------
    record_name : str
        The base file name (without extension) of the record that the
        annotation is associated with.
    extension : str
        The file extension of the file the annotation is stored in.
    sample : ndarray
        A numpy array containing the annotation locations in samples relative to
        the beginning of the record.
    sample_indices : ndarray
        Readable alias for ``sample``. These are positions, not signal values.
    symbol : list, numpy array, optional
        The symbols used to display the annotation labels. List or numpy array.
        If this field is present, `label_store` must not be present.
    symbols : list, numpy array, optional
        Readable alias for ``symbol``.
    subtype : ndarray, optional
        A numpy array containing the marked class/category of each annotation.
    subtypes : ndarray, optional
        Readable alias for ``subtype``.
    chan : ndarray, optional
        A numpy array containing the signal channel associated with each
        annotation.
    channels : ndarray, optional
        Readable alias for ``chan``. Both names refer to the same array. The
        new name accepts a one-dimensional NumPy array of whole numbers from
        0 through 255, or ``None``.
    num : ndarray, optional
        A numpy array containing the labelled annotation number for each
        annotation.
    numbers : ndarray, optional
        Readable alias for ``num``.
    aux_note : list, optional
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.
    notes : list, optional
        Readable alias for ``aux_note``.
    fs : int, float, optional
        The sampling frequency of the record.
    label_store : ndarray, optional
        The integer value used to store/encode each annotation label
    label_codes : ndarray, optional
        Readable alias for ``label_store``.
    description : list, optional
        A list containing the descriptive string of each annotation label.
    descriptions : list, optional
        Readable alias for ``description``.
    n_annotations : int
        Current number of annotations, computed from ``sample``.
    custom_labels : pandas dataframe, optional
        The custom annotation labels defined in the annotation file. Maps
        the relationship between the three label fields. The data type is a
        pandas DataFrame with three columns:
        ['label_store', 'symbol', 'description'].
    contained_labels : pandas dataframe, optional
        The unique labels contained in this annotation. Same structure as
        `custom_labels`.

    Examples
    --------
    >>> import numpy as np
    >>> import wfdb
    >>> ann1 = wfdb.Annotation(record_name='rec1', extension='atr',
    ...                        sample_indices=np.array([10, 20, 400]),
    ...                        symbols=['N', 'N', '['],
    ...                        notes=[None, None, 'Serious Vfib'])

    """

    def __init__(
        self,
        record_name,
        extension,
        sample=None,
        symbol=None,
        subtype=None,
        chan=None,
        num=None,
        aux_note=None,
        fs=None,
        label_store=None,
        description=None,
        custom_labels=None,
        contained_labels=None,
        *,
        sample_indices=None,
        symbols=None,
        subtypes=None,
        channels=None,
        numbers=None,
        notes=None,
        label_codes=None,
        descriptions=None,
    ):
        aliases = (
            ("sample", sample, "sample_indices", sample_indices),
            ("symbol", symbol, "symbols", symbols),
            ("subtype", subtype, "subtypes", subtypes),
            ("chan", chan, "channels", channels),
            ("num", num, "numbers", numbers),
            ("aux_note", aux_note, "notes", notes),
            ("label_store", label_store, "label_codes", label_codes),
            ("description", description, "descriptions", descriptions),
        )
        for old_name, old_value, new_name, new_value in aliases:
            if old_value is not None and new_value is not None:
                raise TypeError(f"cannot specify both {old_name} and {new_name}")
        if sample is None and sample_indices is None:
            raise TypeError("missing required argument: sample or sample_indices")
        self.record_name = record_name
        self.extension = extension

        self.sample = sample
        self.symbol = symbol

        self.subtype = subtype
        self.chan = chan
        self.num = num
        self.aux_note = aux_note
        self.fs = fs

        self.label_store = label_store
        self.description = description

        self.custom_labels = custom_labels
        self.contained_labels = contained_labels

        for _, _, new_name, new_value in aliases:
            if new_value is not None:
                setattr(self, new_name, new_value)

        self.ann_len = len(self.sample)

        # __label_map__: (storevalue, symbol, description) hidden attribute

    def _set_checked_alias(self, legacy_name, alias_name, value):
        """Set a new spelling, preserving the legacy field if validation fails."""
        if (
            legacy_name in {"sample", "subtype", "num", "label_store"}
            and isinstance(value, np.ndarray)
            and value.dtype.kind == "O"
            and any(isinstance(item, (bool, np.bool_)) for item in value)
        ):
            raise TypeError(f"{alias_name} must contain whole numbers")
        previous = getattr(self, legacy_name)
        checked_value = value
        if legacy_name in {"symbol", "description"} and isinstance(
            value, (list, np.ndarray)
        ):
            # Raw label codes can have symbols or descriptions that the reader
            # cannot map. The writer accepts these missing values when codes
            # are present, so validate only the known labels here.
            if any(_is_missing_label(item) for item in value):
                checked_value = [item for item in value if not _is_missing_label(item)]
        setattr(self, legacy_name, checked_value)
        if value is not None:
            try:
                self.check_field(legacy_name)
            except (TypeError, ValueError) as exc:
                setattr(self, legacy_name, previous)
                raise type(exc)(f"{alias_name}: {exc}") from exc
        setattr(self, legacy_name, value)

    @property
    def sample_indices(self):
        """Return annotation positions in samples, also available as ``sample``."""
        return self.sample

    @sample_indices.setter
    def sample_indices(self, value):
        if value is None:
            raise TypeError("sample_indices must be a one-dimensional NumPy array")
        self._set_checked_alias("sample", "sample_indices", value)
        self.ann_len = len(self.sample)

    @property
    def symbols(self):
        """Return annotation label symbols, also available as ``symbol``."""
        return self.symbol

    @symbols.setter
    def symbols(self, value):
        self._set_checked_alias("symbol", "symbols", value)

    @property
    def subtypes(self):
        """Return annotation subtypes, also available as ``subtype``."""
        return self.subtype

    @subtypes.setter
    def subtypes(self, value):
        self._set_checked_alias("subtype", "subtypes", value)

    @property
    def channels(self):
        """Return the per-annotation channel array, also available as ``chan``."""
        return self.chan

    @channels.setter
    def channels(self, value):
        if value is not None:
            if not isinstance(value, np.ndarray) or value.ndim != 1:
                raise TypeError("channels must be a one-dimensional NumPy array")
            if value.dtype.kind not in "iufO":
                raise TypeError("channels must contain whole numbers")
            if value.dtype.kind == "O" and any(
                isinstance(item, (bool, np.bool_)) for item in value
            ):
                raise TypeError("channels must contain whole numbers")
            _check_whole_numbers(value, "channels")
            if len(value) and (min(value) < 0 or max(value) > 255):
                raise ValueError("channels must contain values from 0 through 255")
        self.chan = value

    @property
    def numbers(self):
        """Return annotation numbers, also available as ``num``."""
        return self.num

    @numbers.setter
    def numbers(self, value):
        self._set_checked_alias("num", "numbers", value)

    @property
    def notes(self):
        """Return auxiliary notes, also available as ``aux_note``."""
        return self.aux_note

    @notes.setter
    def notes(self, value):
        self._set_checked_alias("aux_note", "notes", value)

    @property
    def label_codes(self):
        """Return encoded annotation labels, also available as ``label_store``."""
        return self.label_store

    @label_codes.setter
    def label_codes(self, value):
        self._set_checked_alias("label_store", "label_codes", value)

    @property
    def descriptions(self):
        """Return annotation label descriptions, also available as ``description``."""
        return self.description

    @descriptions.setter
    def descriptions(self, value):
        self._set_checked_alias("description", "descriptions", value)

    @property
    def n_annotations(self):
        """Return the current number of annotation sample positions."""
        return len(self.sample)

    def __eq__(self, other):
        """Equal comparison operator for objects of this type.

        Parameters
        ----------
        other : object
            The object that is being compared to self.

        Returns
        -------
        bool
            Determines if the objects are equal (True) or not equal (False).

        """
        att1 = self.__dict__
        att2 = other.__dict__

        if set(att1.keys()) != set(att2.keys()):
            print("keyset")
            return False

        for k in att1.keys():
            v1 = att1[k]
            v2 = att2[k]

            if type(v1) != type(v2):
                print(k)
                return False

            if isinstance(v1, np.ndarray):
                if not np.array_equal(v1, v2):
                    print(k)
                    return False
            elif isinstance(v1, pd.DataFrame):
                if not v1.equals(v2):
                    print(k)
                    return False
            else:
                if v1 != v2:
                    print(k)
                    return False

        return True

    def apply_range(self, sampfrom=0, sampto=None):
        """Keep only the annotation items between the desired sample values.

        Every field with one value per annotation that is set (such as
        `symbol` and `aux_note`) is kept for the same annotations. Fields that
        are not set are left as None. If the labels have been summarized in
        `contained_labels`, the summary is made again for the annotations that
        are kept.

        Parameters
        ----------
        sampfrom : int, optional
            The first sample number for annotations to be kept.
        sampto : int, optional
            The sample number at which to stop: annotations before this
            sample are kept, as in `rdrecord`. If None, there is no upper
            limit.

        """
        n_annotations = len(self.sample)
        kept = self.sample >= sampfrom
        if sampto is not None:
            kept &= self.sample < sampto
        kept_inds = np.flatnonzero(kept)

        for field in [
            "sample",
            "label_store",
            "symbol",
            "description",
            "subtype",
            "chan",
            "num",
            "aux_note",
        ]:
            values = getattr(self, field)
            if values is None or np.ndim(values) == 0 or len(values) != n_annotations:
                continue
            if isinstance(values, np.ndarray):
                setattr(self, field, values[kept_inds])
            else:
                setattr(self, field, [values[i] for i in kept_inds])

        self.ann_len = len(self.sample)

        # A summary of the labels would still count the annotations removed
        if self.contained_labels is not None:
            self.get_contained_labels()

    def write(self, path: str | os.PathLike[str], *, write_fs: bool = True) -> None:
        """Write this annotation to a destination filename.

        This uses :func:`write_annotations` and leaves this object unchanged.
        The path must include the annotator extension, such as ``"100.atr"``.
        An empty annotation writes no events but can still store its sampling
        frequency and custom label definitions.
        The legacy ``wrann`` method retains its existing signature.

        Parameters
        ----------
        path : str or os.PathLike
            Complete local or supported cloud annotation filename.
        write_fs : bool, optional
            Store this annotation's sampling frequency if available. Defaults
            to True, as in ``write_annotations``; ``wrann`` defaults to False.

        Returns
        -------
        None

        """
        write_annotations(path, self, write_fs=write_fs)

    @deprecated_legacy_name("Annotation.wrann", "Annotation.write")
    def wrann(self, write_fs=False, write_dir=""):
        """Write a WFDB annotation file from this object.

        Parameters
        ----------
        write_fs : bool, optional
            Whether to write the `fs` attribute to the file.
        write_dir : str, optional
            The local directory or cloud URI in which to write the file.

        Returns
        -------
        N/A

        """
        check_cloud_write(write_dir)

        # A read may contain raw codes without a known symbol or description.
        # Resolve each available label before falling back to its raw code.
        if self.label_store is not None:
            has_missing_label = any(
                values is not None and any(_is_missing_label(v) for v in values)
                for values in (self.symbol, self.description)
            )
            if has_missing_label:
                n_annotations = len(self.sample)
                if len(self.label_store) != n_annotations:
                    raise ValueError(
                        "The lengths of the 'sample' and 'label_store' fields do not match"
                    )
                label_map = self.create_label_map(inplace=False)
                mappings = {
                    field: {
                        value: int(code)
                        for code, value in zip(
                            label_map["label_store"], label_map[field]
                        )
                        if isinstance(value, str_types)
                    }
                    for field in ("symbol", "description")
                }
                for field in ("symbol", "description"):
                    values = getattr(self, field)
                    if values is None:
                        continue
                    if len(values) != n_annotations:
                        raise ValueError(
                            f"The lengths of the 'sample' and '{field}' fields "
                            "do not match"
                        )
                    for value in values:
                        if _is_missing_label(value):
                            continue
                        if not isinstance(value, str_types):
                            raise TypeError(
                                f"Subelements of the {field} field must be strings"
                            )
                        if value not in mappings[field]:
                            raise ValueError(
                                f"The {field} value {value!r} has no label code"
                            )

                output = copy.copy(self)
                output.label_store = self.label_store.copy()
                for i in range(n_annotations):
                    for field in ("symbol", "description"):
                        values = getattr(self, field)
                        if values is not None and not _is_missing_label(values[i]):
                            output.label_store[i] = mappings[field][values[i]]
                            break
                output.symbol = None
                output.description = None
                output.wrann(write_fs=write_fs, write_dir=write_dir)
                return

        if is_cloud_path(write_dir):
            check_cloud_write(write_dir)
            with staged_cloud_write(write_dir) as staging:
                self.wrann(write_fs=write_fs, write_dir=staging)
            return

        for field in ["record_name", "extension"]:
            if getattr(self, field) is None:
                raise ValueError(f"The {field} field is required to write annotations")

        present_label_fields = self.get_label_fields()
        if not present_label_fields and len(self.sample):
            raise ValueError(
                "A non-empty annotation needs at least one label field: "
                "label_store, symbol, or description"
            )

        # Check the validity of individual fields
        self.check_fields()

        # Standardize the format of the custom_labels field
        self.standardize_custom_labels()

        # Create the label map used in this annotaion
        self.create_label_map()

        # Check the cohesion of fields
        self.check_field_cohesion(present_label_fields)

        if len(self.sample) == 0:
            self.wr_ann_file(write_fs=write_fs, write_dir=write_dir)
            return

        # Calculate the label_store field if necessary
        if "label_store" not in present_label_fields:
            self.convert_label_attribute(
                source_field=present_label_fields[0], target_field="label_store"
            )

        # Calculate the symbol field if necessary
        if "symbol" not in present_label_fields and (
            self.label_store is None
            or set(self.label_store).issubset(self.__label_map__.index)
        ):
            self.convert_label_attribute(
                source_field=present_label_fields[0], target_field="symbol"
            )

        # Write the header file using the specified fields
        self.wr_ann_file(write_fs=write_fs, write_dir=write_dir)

        return

    def get_label_fields(self):
        """Get the present label fields in the object.

        Parameters
        ----------
        N/A

        Returns
        -------
        present_label_fields : list
            All of the present label fields in the object.

        """
        present_label_fields = []
        for field in ann_label_fields:
            if getattr(self, field) is not None:
                present_label_fields.append(field)

        return present_label_fields

    def check_fields(self):
        """Check the set fields of the annotation object.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        # Check all set fields
        for field in ALLOWED_TYPES:
            if getattr(self, field) is not None:
                # Check the type of the field's elements
                self.check_field(field)
        return

    def check_field(self, field):
        """Check a particular annotation field.

        Parameters
        ----------
        field : str
            The annotation field to be checked.

        Returns
        -------
        N/A

        """
        item = getattr(self, field)

        if not isinstance(item, ALLOWED_TYPES[field]):
            raise TypeError(f"The {field} field must be {_FIELD_TYPE_NAMES[field]}")

        # Numerical annotation fields: sample, label_store, subtype, chan, num.
        # Whole-number floats (for example, the output of a detector) and
        # object arrays of numbers are accepted, as the writer converts them
        # to integers. Any other value would be truncated when written.
        if ALLOWED_TYPES[field] == (np.ndarray,):
            if item.ndim != 1:
                raise TypeError(f"The {field} field must be {_FIELD_TYPE_NAMES[field]}")
            if item.dtype.kind not in "iufO":
                raise TypeError(f"The {field} field must contain integers")
            _check_whole_numbers(item, field)

        # Field specific checks
        if field == "record_name":
            if _header._RECORD_NAME.fullmatch(self.record_name) is None:
                raise ValueError(f"record_name {_header._RECORD_NAME_RULE}")
        elif field == "extension":
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", self.extension) is None:
                raise ValueError(
                    "extension must contain only letters, digits, "
                    "underscores, or hyphens."
                )
        elif field == "fs":
            if not 0 < self.fs < np.inf:
                raise ValueError("The fs field must be a positive finite number")
        elif field == "custom_labels":
            # The role of this section is just to check the
            # elements of this item, without utilizing
            # any other fields. No format conversion
            # or free value looksups etc are done.

            # Check the structure of the subelements
            if isinstance(item, pd.DataFrame):
                column_names = list(item)
                if "symbol" in column_names and "description" in column_names:
                    if "label_store" in column_names:
                        label_store = list(item["label_store"].values)
                    else:
                        label_store = None
                    symbol = item["symbol"].values
                    description = item["description"].values
                else:
                    raise ValueError(
                        "".join(
                            [
                                "If the "
                                + field
                                + " field is pandas dataframe, its columns",
                                " must be one of the following:\n-[label_store, symbol, description]",
                                "\n-[symbol, description]",
                            ]
                        )
                    )
            else:
                if set([len(i) for i in item]) == {2}:
                    label_store = None
                    symbol = [i[0] for i in item]
                    description = [i[1] for i in item]
                elif set([len(i) for i in item]) == {3}:
                    label_store = [i[0] for i in item]
                    symbol = [i[1] for i in item]
                    description = [i[2] for i in item]
                else:
                    raise ValueError(
                        "".join(
                            [
                                "If the "
                                + field
                                + " field is an array-like object, its subelements",
                                " must be one of the following:\n- tuple triplets storing: ",
                                "(label_store, symbol, description)\n- tuple pairs storing: ",
                                "(symbol, description)",
                            ]
                        )
                    )

            # Check the values of the subelements
            if label_store:
                if len(item) != len(set(label_store)):
                    raise ValueError(
                        "The label_store values of the "
                        + field
                        + " field must be unique"
                    )

                if min(label_store) < 1 or max(label_store) > 49:
                    raise ValueError(
                        "The label_store values of the custom_labels field must be between 1 and 49"
                    )

            if len(item) != len(set(symbol)):
                raise ValueError(
                    "The symbol values of the " + field + " field must be unique"
                )

            for i in range(len(item)):
                if label_store:
                    if not hasattr(label_store[i], "__index__"):
                        raise TypeError(
                            "The label_store values of the "
                            + field
                            + " field must be integer-like"
                        )

                if not isinstance(symbol[i], str_types) or not symbol[i]:
                    raise ValueError(
                        "The symbol values of the "
                        + field
                        + " field must be non-empty strings"
                    )

                if bool(re.search("[ \t\n\r\f\v]", symbol[i])):
                    raise ValueError(
                        "The symbol values of the "
                        + field
                        + " field must not contain whitespace characters"
                    )

                if description[i] is not None and not isinstance(
                    description[i], str_types
                ):
                    raise TypeError(
                        "The description values of the "
                        + field
                        + " field must be strings or None"
                    )

                # Would be good to enforce this but existing garbage annotations have
                # tabs and newlines...
                # if bool(re.search('[\t\n\r\f\v]', description[i])):
                #    raise ValueError(
                #        "The description values of the "
                #        + field
                #        + " field must not contain tabs or newlines"
                #    )

        # The string fields
        elif field in ["symbol", "description", "aux_note"]:
            uniq_elements = set(item)
            # None means no note, the same as an empty string
            if field == "aux_note":
                uniq_elements.discard(None)

            for e in uniq_elements:
                if not isinstance(e, str_types):
                    raise TypeError(
                        "Subelements of the " + field + " field must be strings"
                    )

            if field == "symbol":
                for e in uniq_elements:
                    if not e:
                        raise ValueError(
                            "Subelements of the " + field + " field must not be empty"
                        )
                    if bool(re.search("[ \t\n\r\f\v]", e)):
                        raise ValueError(
                            "Subelements of the "
                            + field
                            + " field may not contain whitespace characters"
                        )
            else:
                for e in uniq_elements:
                    if bool(re.search("[\t\n\r\f\v]", e)):
                        raise ValueError(
                            "Subelements of the "
                            + field
                            + " field must not contain tabs or newlines"
                        )

            if field == "aux_note":
                # Each note is stored as Latin-1 bytes after a one-byte length.
                for e in uniq_elements:
                    try:
                        n_bytes = len(e.encode("latin-1"))
                    except UnicodeEncodeError:
                        raise ValueError(
                            f"aux_note {e!r} contains characters that can't be "
                            "written (only Latin-1 characters are supported)"
                        ) from None
                    if n_bytes > 255:
                        raise ValueError(
                            f"aux_note values must be at most 255 characters, "
                            f"but one has {n_bytes}"
                        )

        elif field == "sample":
            if len(self.sample) == 0:
                return
            # Larger sample numbers would lose precision as floats, and would
            # need millions of SKIP elements (one per 2**31 - 1 samples).
            if max(self.sample) >= MAX_ANNOTATION_SAMPLE:
                raise ValueError(
                    "The 'sample' field must only contain values below 2**53"
                )
            if min(self.sample) < 0:
                raise ValueError(
                    "The 'sample' field must only contain non-negative integers"
                )
            # Signed integers, so that differences of unsigned values cannot
            # wrap around
            sample = self.sample.astype(np.int64)
            sampdiffs = np.diff(sample, prepend=0)
            if min(sampdiffs) < 0:
                raise ValueError(
                    "The 'sample' field must contain monotonically increasing sample numbers"
                )

        elif field == "label_store":
            if len(item) and (min(item) < 1 or max(item) > 49):
                raise ValueError("The label_store values must be between 1 and 49")

        # The C WFDB library stores num/sub/chan as chars.
        elif field == "subtype":
            # signed character
            if len(self.subtype) and (
                min(self.subtype) < -128 or max(self.subtype) > 127
            ):
                raise ValueError(
                    "The 'subtype' field must only contain integers from -128 to 127"
                )
        elif field == "chan":
            # un_signed character
            if len(self.chan) and (min(self.chan) < 0 or max(self.chan) > 255):
                raise ValueError(
                    "The 'chan' field must only contain non-negative integers up to 255"
                )
        elif field == "num":
            # signed character
            if len(self.num) and (min(self.num) < -128 or max(self.num) > 127):
                raise ValueError(
                    "The 'num' field must only contain integers from -128 to 127"
                )

        return

    def check_field_cohesion(self, present_label_fields):
        """Check that the content and structure of the fields are consistent.

        Parameters
        ----------
        present_label_fields : list
            All of the present label fields in the object.

        Returns
        -------
        N/A

        """
        # Ensure all written annotation fields have the same length
        nannots = len(self.sample)

        for field in [
            "sample",
            "num",
            "subtype",
            "chan",
            "aux_note",
        ] + present_label_fields:
            if getattr(self, field) is not None:
                if len(getattr(self, field)) != nannots:
                    raise ValueError(
                        "The lengths of the 'sample' and '"
                        + field
                        + "' fields do not match"
                    )

        # Ensure all label fields are defined by the label map. This has to be checked
        # because it is possible the user defined (or lack of) custom_labels does not
        # capture all the labels present.
        for field in present_label_fields:
            if field == "label_store":
                # The file format permits numeric codes absent from the
                # standard symbol table. Their range was checked above.
                continue
            defined_values = self.__label_map__[field].values

            if set(getattr(self, field)) - set(defined_values) != set():
                raise ValueError(
                    "\n".join(
                        [
                            "\nThe "
                            + field
                            + " field contains elements not encoded in the stardard WFDB annotation labels, or this object's custom_labels field",
                            "- To see the standard WFDB annotation labels, call: show_annotation_labels()",
                            "- To transfer non-encoded symbol items into the aux_note field, call: self.sym_to_aux()",
                            "- To define custom labels, set the custom_labels field as a list of tuple triplets with format: (label_store, symbol, description)",
                        ]
                    )
                )

        return

    def standardize_custom_labels(self):
        """Set the custom_labels field to a standardized format.

        The format is a 3 column pandas df with ann_label_fields as columns.

        Does nothing if there are no custom labels defined.
        Does nothing if custom_labels is already a df with all 3 columns.

        If custom_labels is an iterable of pairs/triplets, this
        function will convert it into a df.

        If the label_store attribute is not already defined, this
        function will automatically choose values by trying to use:
        1. The undefined store values from the standard WFDB annotation
           label map.
        2. The unused label store values. This is extracted by finding the
           set of all labels contained in this annotation object and seeing
           which symbols/descriptions are not used.

        If there are more custom labels defined than there are enough spaces,
        even in condition 2 from above, this function will raise an error.

        This function must work when called as a standalone.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        custom_labels = self.custom_labels

        if custom_labels is None:
            return

        self.check_field("custom_labels")

        # Convert to dataframe if not already
        if not isinstance(custom_labels, pd.DataFrame):
            if len(self.custom_labels[0]) == 2:
                symbol = self.get_custom_label_attribute("symbol")
                description = self.get_custom_label_attribute("description")
                custom_labels = pd.DataFrame(
                    {"symbol": symbol, "description": description}
                )
            else:
                label_store = self.get_custom_label_attribute("label_store")
                symbol = self.get_custom_label_attribute("symbol")
                description = self.get_custom_label_attribute("description")
                custom_labels = pd.DataFrame(
                    {
                        "label_store": label_store,
                        "symbol": symbol,
                        "description": description,
                    }
                )
            custom_labels["description"] = pd.Series(description, dtype=object)

        # Assign label_store values to the custom labels if not defined
        if "label_store" not in list(custom_labels):
            undefined_label_stores = self.get_undefined_label_stores()

            if len(custom_labels) > len(undefined_label_stores):
                available_label_stores = self.get_available_label_stores()
            else:
                available_label_stores = undefined_label_stores

            n_custom_labels = custom_labels.shape[0]

            if n_custom_labels > len(available_label_stores):
                raise ValueError(
                    "There are more custom_label definitions than storage values available for them."
                )

            custom_labels["label_store"] = available_label_stores[:n_custom_labels]

        custom_labels = custom_labels.set_index(custom_labels["label_store"].values)
        custom_labels = custom_labels[list(ann_label_fields)]

        self.custom_labels = custom_labels

        return

    def get_undefined_label_stores(self):
        """Get the label_store values not defined in the standard WFDB labels.

        Parameters
        ----------
        N/A

        Returns
        -------
        list
            The label_store values not found in WFDB annotation labels.

        """
        return list(set(range(50)) - set(ann_label_table["label_store"]))

    def get_available_label_stores(self, usefield="tryall"):
        """Get the label store values that may be used for writing this annotation.

        Available store values include:
        - the undefined values in the standard WFDB labels
        - the store values not used in the current
          annotation object.
        - the store values whose standard WFDB symbols/descriptions
          match those of the custom labels (if custom_labels exists)

        Parameters
        ----------
        usefield : str, optional
            If 'usefield' is explicitly specified, the function will use that
            field to figure out available label stores. If 'usefield'
            is set to 'tryall', the function will choose one of the contained
            attributes by checking availability in the order: label_store, symbol,
            description.

        Returns
        -------
        available_label_stores : set
            The available store values used for writing the annotation.

        """
        # Figure out which field to use to get available labels stores.
        if usefield == "tryall":
            if self.label_store is not None:
                usefield = "label_store"
            elif self.symbol is not None:
                usefield = "symbol"
            elif self.description is not None:
                usefield = "description"
            else:
                raise ValueError(
                    "No label fields are defined. At least one of the following is required: ",
                    ann_label_fields,
                )
            return self.get_available_label_stores(usefield=usefield)
        # Use the explicitly stated field to get available stores.
        else:
            # If usefield == 'label_store', there are slightly fewer/different steps
            # compared to if it were another option

            contained_field = getattr(self, usefield)

            # Get the unused label_store values
            if usefield == "label_store":
                unused_label_stores = (
                    set(ann_label_table["label_store"].values) - contained_field
                )
            else:
                # the label_store values from the standard WFDB annotation labels
                # whose symbols are not contained in this annotation
                unused_field = set(ann_label_table[usefield].values) - contained_field
                unused_label_stores = ann_label_table.loc[
                    ann_label_table[usefield] in unused_field, "label_store"
                ].values

            # Get the standard WFDB label_store values overwritten by the
            # custom_labels if any
            if self.custom_symbols is not None:
                custom_field = set(self.get_custom_label_attribute(usefield))
                if usefield == "label_store":
                    overwritten_label_stores = set(custom_field).intersection(
                        set(ann_label_table["label_store"])
                    )
                else:
                    overwritten_fields = set(custom_field).intersection(
                        set(ann_label_table[usefield])
                    )
                    overwritten_label_stores = ann_label_table.loc[
                        ann_label_table[usefield] in overwritten_fields,
                        "label_store",
                    ].values
            else:
                overwritten_label_stores = set()

            # The undefined values in the standard WFDB labels
            undefined_label_stores = self.get_undefined_label_stores()
            # Final available label stores = undefined + unused + overwritten
            available_label_stores = (
                set(undefined_label_stores)
                .union(set(unused_label_stores))
                .union(overwritten_label_stores)
            )

            return available_label_stores

    def get_custom_label_attribute(self, attribute):
        """Get a list of one custom_labels attribute.

        The attribute is label_store, symbol, or description. The custom_labels variable
        could be in a number of formats.

        Parameters
        ----------
        attribute : str
            The selected attribute to generate the list.

        Returns
        -------
        a : list
            All of the custom_labels attributes.

        """
        if attribute not in ann_label_fields:
            raise ValueError("Invalid attribute specified")

        if isinstance(self.custom_labels, pd.DataFrame):
            if "label_store" not in list(self.custom_labels):
                raise ValueError("label_store not defined in custom_labels")
            a = list(self.custom_labels[attribute].values)
        else:
            if len(self.custom_labels[0]) == 2:
                if attribute == "label_store":
                    raise ValueError("label_store not defined in custom_labels")
                elif attribute == "symbol":
                    a = [l[0] for l in self.custom_labels]
                elif attribute == "description":
                    a = [l[1] for l in self.custom_labels]
            else:
                if attribute == "label_store":
                    a = [l[0] for l in self.custom_labels]
                elif attribute == "symbol":
                    a = [l[1] for l in self.custom_labels]
                elif attribute == "description":
                    a = [l[2] for l in self.custom_labels]

        return a

    def create_label_map(self, inplace=True):
        """Creates mapping df based on ann_label_table and self.custom_labels.

        Table composed of entire WFDB standard annotation table, overwritten/appended
        with custom_labels if any. Sets __label_map__ attribute, or returns value.

        Parameters
        ----------
        inplace : bool, optional
            Determines whether to add the label map to the current
            object (True) or as a return variable (False).

        Returns
        -------
        label_map : pandas DataFrame
            Mapping based on ann_label_table and self.custom_labels.

        """
        label_map = ann_label_table.copy()

        if self.custom_labels is not None:
            self.standardize_custom_labels()
            if self.custom_labels["description"].isna().any():
                label_map["description"] = label_map["description"].astype(object)
            for i in self.custom_labels.index:
                label_map.loc[i] = self.custom_labels.loc[i]

        if inplace:
            self.__label_map__ = label_map
        else:
            return label_map

    def wr_ann_file(self, write_fs, write_dir=""):
        """Calculate the bytes to encode the annotations and write them to the file.

        Parameters
        ----------
        write_fs : bool
            Whether to write the `fs` attribute to the file.
        write_dir : str, optional
            The output directory in which the header is written.

        Returns
        -------
        N/A

        """
        # Calculate the fs bytes to write if present and desired to write
        if write_fs:
            fs_bytes = self.calc_fs_bytes()
        else:
            fs_bytes = []
        # Calculate the custom_labels bytes to write if present
        cl_bytes = self.calc_cl_bytes()
        # Calculate the core field bytes to write
        core_bytes = self.calc_core_bytes()

        # Mark the end of the special annotation types if needed
        if len(fs_bytes) or len(cl_bytes):
            end_special_bytes = [0, 236, 255, 255, 255, 255, 1, 0]
        else:
            end_special_bytes = []

        # Write the file
        with open(
            os.path.join(write_dir, self.record_name + "." + self.extension),
            "wb",
        ) as f:
            # Combine all bytes to write: fs (if any), custom annotations (if any), main
            # content, file terminator
            np.concatenate(
                (
                    fs_bytes,
                    cl_bytes,
                    end_special_bytes,
                    core_bytes,
                    np.array([0, 0]),
                )
            ).astype("u1").tofile(f)

        return

    def calc_fs_bytes(self):
        """Calculate the bytes written to the annotation file for the fs field.

        Parameters
        ----------
        N/A

        Returns
        -------
        list, ndarray
            All of the bytes to be written to the annotation file.

        """
        if self.fs is None:
            return []

        # Initial indicators of encoding fs
        data_bytes = [
            0,
            88,
            0,
            252,
            35,
            35,
            32,
            116,
            105,
            109,
            101,
            32,
            114,
            101,
            115,
            111,
            108,
            117,
            116,
            105,
            111,
            110,
            58,
            32,
        ]

        # Drop a trailing .0 only. Rounding can turn a small frequency into zero.
        fschars = str(self.fs).removesuffix(".0")
        ndigits = len(fschars)

        for i in range(ndigits):
            data_bytes.append(ord(fschars[i]))

        # Fill in the aux_note length
        data_bytes[2] = ndigits + 20

        # odd number of digits
        if ndigits % 2:
            data_bytes.append(0)

        return np.array(data_bytes).astype("u1")

    def calc_cl_bytes(self):
        """Calculate the bytes written for the custom_labels field.

        Parameters
        ----------
        N/A

        Returns
        -------
        list, ndarray
            All of the bytes to be written to the annotation file.

        """
        if self.custom_labels is None:
            return []

        # The start wrapper: '0 NOTE length aux_note ## annotation type definitions'
        headbytes = [
            0,
            88,
            30,
            252,
            35,
            35,
            32,
            97,
            110,
            110,
            111,
            116,
            97,
            116,
            105,
            111,
            110,
            32,
            116,
            121,
            112,
            101,
            32,
            100,
            101,
            102,
            105,
            110,
            105,
            116,
            105,
            111,
            110,
            115,
        ]

        # The end wrapper: '0 NOTE length aux_note ## end of definitions' followed by
        # SKIP -1, +1
        tailbytes = [
            0,
            88,
            21,
            252,
            35,
            35,
            32,
            101,
            110,
            100,
            32,
            111,
            102,
            32,
            100,
            101,
            102,
            105,
            110,
            105,
            116,
            105,
            111,
            110,
            115,
            0,
        ]

        custom_bytes = []

        for i in self.custom_labels.index:
            custom_bytes += custom_triplet_bytes(
                list(self.custom_labels.loc[i, list(ann_label_fields)])
            )

        # writecontent = []
        # for i in range(len(self.custom_labels)):
        #     writecontent.append(
        #         [
        #             freenumbers[i],
        #             list(custom_labels.keys())[i],
        #             list(custom_labels.values())[i],
        #         ]
        #     )

        # custombytes = [customcode2bytes(triplet) for triplet in writecontent]
        # custombytes = [item for sublist in custombytes for item in sublist]

        return np.array(headbytes + custom_bytes + tailbytes).astype("u1")

    def calc_core_bytes(self):
        """Convert all used annotation fields into bytes to write.

        Parameters
        ----------
        N/A

        Returns
        -------
        list, ndarray
            All of the bytes to be written to the annotation file.

        """
        if len(self.sample) == 0:
            return np.array([], dtype="u1")

        # The difference sample to write. Sample numbers stored as floats
        # have been checked to be whole numbers.
        sample = self.sample.astype(np.int64)
        if len(sample) == 1:
            sampdiff = np.array([sample[0]])
        else:
            sampdiff = np.concatenate(([sample[0]], np.diff(sample)))

        # Create a copy of the annotation object with a
        # compact version of fields to write
        compact_annotation = copy.deepcopy(self)
        compact_annotation.compact_fields()

        # The optional fields to be written. Write if they are not None or all empty
        extra_write_fields = []

        for field in ["num", "subtype", "chan", "aux_note"]:
            if not isblank(getattr(compact_annotation, field)):
                extra_write_fields.append(field)

        data_bytes = []

        # Allow use of custom labels
        label_table = ann_label_table
        if self.custom_labels is not None:
            label_table = pd.concat(
                [label_table, self.custom_labels], ignore_index=True
            )

        # Use raw codes when some codes have no symbol in the label table.
        if self.symbol is None:
            typecodes = {int(code): int(code) for code in np.unique(self.label_store)}
            labels = self.label_store
        else:
            typecodes = {
                label_table.iloc[i]["symbol"]: label_table.iloc[i]["label_store"]
                for i in range(len(label_table))
            }
            labels = self.symbol

        # Iterate across all fields one index at a time
        for i in range(len(sampdiff)):
            # Process the samp (difference) and sym items
            data_bytes.append(
                field2bytes("samptype", [sampdiff[i], labels[i]], typecodes)
            )

            # Process the extra optional fields
            for field in extra_write_fields:
                value = getattr(compact_annotation, field)[i]
                if value is not None:
                    data_bytes.append(field2bytes(field, value, typecodes))

        # Flatten and convert to correct format
        data_bytes = np.array(
            [item for sublist in data_bytes for item in sublist]
        ).astype("u1")

        return data_bytes

    def compact_fields(self):
        """Compact the fields to write as few bytes as possible.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        # Number of annotations
        nannots = len(self.sample)

        # Chan and num carry over previous fields. Get lists of as few
        # elements to write as possible
        self.chan = compact_carry_field(self.chan)
        self.num = compact_carry_field(self.num)

        # Elements of 0 (default) do not need to be written for subtype.
        # num and sub are signed in original c package...
        if self.subtype is not None:
            if isinstance(self.subtype, list):
                for i in range(nannots):
                    if self.subtype[i] == 0:
                        self.subtype[i] = None
                if np.array_equal(self.subtype, [None] * nannots):
                    self.subtype = None
            else:
                zero_inds = np.where(self.subtype == 0)[0]
                if len(zero_inds) == nannots:
                    self.subtype = None
                else:
                    self.subtype = list(self.subtype)
                    for i in zero_inds:
                        self.subtype[i] = None

        # Empty aux_note strings are not written
        if self.aux_note is not None:
            for i in range(nannots):
                if self.aux_note[i] == "":
                    self.aux_note[i] = None
            if np.array_equal(self.aux_note, [None] * nannots):
                self.aux_note = None

    def sym_to_aux(self):
        """Move non-encoded symbol elements into the aux_note field.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        self.check_field("symbol")

        # Non-encoded symbols
        label_table_map = self.create_label_map(inplace=False)
        external_syms = set(self.symbol) - set(label_table_map["symbol"].values)

        if external_syms == set():
            return

        if self.aux_note is None:
            self.aux_note = [""] * len(self.sample)

        for ext in external_syms:
            for i in [i for i, x in enumerate(self.symbol) if x == ext]:
                if not self.aux_note[i]:
                    self.aux_note[i] = self.symbol[i]
                else:
                    self.aux_note[i] = self.symbol[i] + " " + self.aux_note[i]
                self.symbol[i] = '"'
        return

    def get_contained_labels(self, inplace=True):
        """Get the set of unique labels contained in this annotation.

        Returns a pandas dataframe or sets the contained_labels attribute of the object.
        Requires the label_store field to be set.

        Function will try to use attributes contained in the order:
        1. label_store
        2. symbol
        3. description

        This function should also be called to summarize information about an
        annotation after it has been read. Should not be a helper function
        to others except rdann.

        Parameters
        ----------
        inplace : bool, optional
            Determines whether to add the label map to the current
            object (True) or as a return variable (False).

        Returns
        -------
        contained_labels : pandas DataFrame
            Mapping based on ann_label_table and self.custom_labels.

        """
        if self.custom_labels is not None:
            self.check_field("custom_labels")

        # Create the label map
        label_map = ann_label_table.copy()

        # Convert the tuple triplets into a pandas dataframe if needed
        if isinstance(self.custom_labels, (list, tuple)):
            custom_labels = label_triplets_to_df(self.custom_labels)
        elif isinstance(self.custom_labels, pd.DataFrame):
            # Set the index just in case it doesn't already match the label_store
            self.custom_labels = self.custom_labels.set_index(
                self.custom_labels["label_store"].values
            )
            custom_labels = self.custom_labels
        else:
            custom_labels = None

        # Merge the standard WFDB labels with the custom labels.
        # custom labels values overwrite standard WFDB if overlap.
        if custom_labels is not None:
            if custom_labels["description"].isna().any():
                label_map["description"] = label_map["description"].astype(object)
            for i in custom_labels.index:
                label_map.loc[i] = custom_labels.loc[i]
            # This doesn't work...
            # label_map.loc[custom_labels.index] = custom_labels.loc[
            #     custom_labels.index
            # ]

        # Get the labels using one of the features
        if self.label_store is not None:
            index_vals = set(self.label_store)
            reset_index = False
            counts = np.unique(self.label_store, return_counts=True)
        elif self.symbol is not None:
            index_vals = set(self.symbol)
            label_map = label_map.set_index("symbol", drop=False)
            reset_index = True
            counts = np.unique(self.symbol, return_counts=True)
        elif self.description is not None:
            index_vals = set(self.description)
            label_map = label_map.set_index("description", drop=False)
            reset_index = True
            counts = np.unique(self.description, return_counts=True)
        else:
            raise Exception("No annotation labels contained in object")

        contained_labels = label_map.reindex(list(index_vals)).copy()
        if self.label_store is not None:
            contained_labels["label_store"] = contained_labels.index.to_numpy()

        # Add the counts. With no annotations, there are none to add.
        contained_labels["n_occurrences"] = 0
        for i in range(len(counts[0])):
            contained_labels.loc[counts[0][i], "n_occurrences"] = counts[1][i]
        contained_labels["n_occurrences"] = pd.to_numeric(
            contained_labels["n_occurrences"], downcast="integer"
        )

        if reset_index:
            contained_labels = contained_labels.set_index(
                contained_labels["label_store"].values
            )

        if inplace:
            self.contained_labels = contained_labels
            return
        else:
            return contained_labels

    def set_label_elements(self, wanted_label_elements):
        """Set one or more label elements based on at least one of the others.

        Parameters
        ----------
        wanted_label_elements : list
            All of the desired label elements.

        Returns
        -------
        N/A

        """
        if isinstance(wanted_label_elements, str):
            wanted_label_elements = [wanted_label_elements]

        # Figure out which desired label elements are missing
        missing_elements = [
            e for e in wanted_label_elements if getattr(self, e) is None
        ]

        contained_elements = [
            e for e in ann_label_fields if getattr(self, e) is not None
        ]

        if not contained_elements:
            raise Exception("No annotation labels contained in object")

        for e in missing_elements:
            self.convert_label_attribute(contained_elements[0], e)

        unwanted_label_elements = list(
            set(ann_label_fields) - set(wanted_label_elements)
        )

        self.rm_attributes(unwanted_label_elements)

        return

    def rm_attributes(self, attributes):
        """Remove attributes from object.

        Parameters
        ----------
        attributes : list
            All of the desired attributes to remove.

        Returns
        -------
        N/A

        """
        if isinstance(attributes, str):
            attributes = [attributes]
        for a in attributes:
            setattr(self, a, None)
        return

    def convert_label_attribute(
        self, source_field, target_field, inplace=True, overwrite=True
    ):
        """Convert one label attribute (label_store, symbol, or description) to another.

        Creates mapping df on the fly based on ann_label_table and self.custom_labels.

        Parameters
        ----------
        source_field : str
            The label attribute to be converted.
        target_field : str
            The label attribute that will be converted to.
        inplace : bool, optional
            Determines whether to add the label map to the current
            object (True) or as a return variable (False).
        overwrite : bool, optional
            If True, performs conversion and replaces target field attribute
            even if the target attribute already has a value. If False, does
            not perform conversion in the aforementioned case. Set to
            True (do conversion) if inplace=False.

        Returns
        -------
        target_item : list
            All of the desired target fields.

        """
        if inplace and not overwrite:
            if getattr(self, target_field) is not None:
                return

        label_map = self.create_label_map(inplace=False)
        label_map = label_map.set_index(keys=pd.Index(label_map[source_field].values))

        try:
            target_item = label_map.loc[
                getattr(self, source_field), target_field
            ].values
        except KeyError:
            target_item = label_map.reindex(
                index=getattr(self, source_field), columns=[target_field]
            ).values.flatten()

        if target_field != "label_store":
            # Should already be int64 dtype if target is label_store
            target_item = list(target_item)

        if inplace:
            setattr(self, target_field, target_item)
        else:
            return target_item


def label_triplets_to_df(triplets):
    """Get a pd dataframe from a tuple triplets used to define annotation labels.

    Parameters
    ----------
    triplets : list
        Should come in the form: (label_store, symbol, description).

    Returns
    -------
    label_df : pandas DataFrame
        Captures all of the tuple triplets used to define annotation labels.

    """
    label_df = pd.DataFrame(
        {
            "label_store": np.array([t[0] for t in triplets], dtype="int"),
            "symbol": [t[1] for t in triplets],
            "description": [t[2] for t in triplets],
        }
    )

    label_df = label_df.set_index(label_df["label_store"].values)
    label_df = label_df[list(ann_label_fields)]

    return label_df


def custom_triplet_bytes(custom_triplet):
    """Convert a [label_store, symbol, description] triplet into bytes.

    The bytes define custom labels in the annotation file.

    Parameters
    ----------
    custom_triplet : list
        Triplet of [label_store, symbol, description].

    Returns
    -------
    annbytes : list
        All the bytes converted from the tiplet.

    """
    # Structure: 0, NOTE, len(aux_note), aux_note, (0 null if necessary), where
    # aux_note is '<label_store><space><symbol>' with an optional description
    # after one more space. The symbol may have more than one character. As
    # for any note, its length is stored in one byte, so it can have at most
    # 255 Latin-1 characters.
    label_store, symbol, description = custom_triplet
    note = f"{label_store} {symbol}"
    if description is not None:
        note += f" {description}"
    try:
        encoded = note.encode("latin-1")
    except UnicodeEncodeError:
        raise ValueError(
            f"The custom label {note!r} contains characters that can't be "
            "written (only Latin-1 characters are supported)"
        ) from None
    if len(encoded) > 255:
        raise ValueError(
            "A custom label's number, symbol and description, separated by "
            f"spaces, must be at most 255 characters, but {note[:20]!r}... has "
            f"{len(encoded)}"
        )
    annbytes = [0, 88, len(encoded), 252] + list(encoded)

    if len(annbytes) % 2:
        annbytes.append(0)

    return annbytes


def isblank(x):
    """Tests whether the item is blank.

    Parameters
    ----------
    x : ndarray, list
        The item to be checked.

    Returns
    -------
    bool
        Determines if the item was blank (True) or not (False).

    """
    if x is None:
        return True
    elif isinstance(x, list):
        if set(x) == set([None]):
            return True
    return False


def compact_carry_field(full_field):
    """Return the compact list version of an annotation field (chan or num).

    The field has previous values carried over.

    - The first sample is 0 by default. Only set otherwise if necessary.
    - Only set fields if they are different from their prev field.

    Parameters
    ----------
    full_field : str
        The annotation field to be converted to a list.

    Returns
    -------
    compact_field : list
        Compact list version of the annotation fields.

    """
    # Keep in mind that the field may already be compact or None
    if full_field is None:
        return None

    # List of same length. Place None where element
    # does not need to be written
    compact_field = [None] * len(full_field)

    prev_field = 0

    for i in range(len(full_field)):
        current_field = full_field[i]
        if current_field != prev_field:
            compact_field[i] = current_field
            prev_field = current_field

    # May further simplify
    if np.array_equal(compact_field, [None] * len(full_field)):
        compact_field = None

    return compact_field


def field2bytes(field, value, typecodes):
    """Convert an annotation field into bytes to write.

    Parameters
    ----------
    field : str
        The annotation field of the value to be converted to bytes.
    value : list
        The value to be converted to bytes.
    typecodes : dict
        The mapping between each annotation label an its corresponding typecode.

    Returns
    -------
    data_bytes : list, ndarray
        All of the bytes to be written to the annotation file.

    """
    data_bytes = []

    # samp and sym bytes come together
    if field == "samptype":
        # Numerical value encoding annotation symbol
        typecode = typecodes[value[1]]
        # sample difference
        sd = value[0]

        data_bytes = []

        # Add SKIP element(s) if the sample difference is too large to
        # be stored in the annotation type word.
        #
        # Each SKIP element consists of three words (6 bytes):
        #  - Bytes 0-1 contain the SKIP indicator (59 << 10)
        #  - Bytes 2-3 contain the high 16 bits of the sample difference
        #  - Bytes 4-5 contain the low 16 bits of the sample difference
        # If the total difference exceeds 2**31 - 1, multiple skips must
        # be used. The full-size skips are identical, so they are repeated
        # rather than built one at a time.
        def skip_bytes(n):
            return [
                0,
                59 << 2,
                (n >> 16) & 255,
                (n >> 24) & 255,
                (n >> 0) & 255,
                (n >> 8) & 255,
            ]

        sd = int(sd)
        if sd > 1023:
            n_full, sd = divmod(sd, 0x7FFFFFFF)
            data_bytes += skip_bytes(0x7FFFFFFF) * n_full
            if sd > 1023:
                data_bytes += skip_bytes(sd)
                sd = 0

        # Annotation type itself is stored as a single word:
        #  - bits 0 to 9 store the sample difference (0 to 1023)
        #  - bits 10 to 15 store the type code
        data_bytes += [sd & 255, ((sd & 768) >> 8) + 4 * typecode]

    elif field == "num":
        # First byte stores num
        # second byte stores 60*4 indicator
        data_bytes = [value, 240]
    elif field == "subtype":
        # First byte stores subtype
        # second byte stores 61*4 indicator
        data_bytes = [value, 244]
    elif field == "chan":
        # First byte stores num
        # second byte stores 62*4 indicator
        data_bytes = [value, 248]
    elif field == "aux_note":
        # - First byte stores length of aux_note field
        # - Second byte stores 63*4 indicator
        # - Then store the aux_note string characters
        encoded = value.encode("latin-1")
        data_bytes = [len(encoded), 252] + list(encoded)
        # Zero pad odd length aux_note strings
        if len(encoded) % 2:
            data_bytes.append(0)

    return data_bytes


def write_annotations(
    path: str | os.PathLike[str],
    annotation: Annotation,
    *,
    write_fs: bool = True,
) -> None:
    """Write an ``Annotation`` to a WFDB annotation filename.

    The source object is not changed. This writes a local file or a supported
    cloud URI; ``physionet://`` destinations are not supported. To store
    annotations in a ``.wfdb`` archive, write them with the record, with the
    ``annotations`` argument of :func:`wfdb.write_record`. Empty annotations
    are valid and can still store sampling frequency and custom label
    definitions. The legacy ``wrann`` function and ``Annotation.wrann`` method
    keep their existing signatures.

    Parameters
    ----------
    path : str or os.PathLike
        Complete output filename, including the annotator extension, such as
        ``"100.atr"`` or ``"memory://records/100.atr"``.
    annotation : Annotation
        Annotations to write. Its ``record_name`` and ``extension`` are not
        used for the destination.
    write_fs : bool, optional
        Store the annotation's sampling frequency if it is available.

    Returns
    -------
    None

    Notes
    -----
    If the annotation has raw label codes and some labels have no known name,
    each available symbol takes precedence, followed by its description.
    A missing name falls back to its raw code.

    """
    if not isinstance(annotation, Annotation):
        raise TypeError("annotation must be an Annotation")

    path = os.fspath(path)
    if is_archive_path(path):
        raise ValueError(
            "Annotations cannot be written into a .wfdb archive on their own; "
            "write them with the record instead, with "
            "write_record(path, record, annotations={'atr': annotation})"
        )
    stem, extension = _split_annotation_filename(path)

    if is_cloud_path(path):
        protocol, _, rest = stem.partition("://")
        parent, separator, record_name = rest.rpartition("/")
        write_dir = f"{protocol}://{parent}" if separator else f"{protocol}://"
    else:
        write_dir, record_name = os.path.split(stem)

    check_cloud_write(write_dir)
    output = copy.copy(annotation)
    output.custom_labels = copy.deepcopy(annotation.custom_labels)
    output.record_name = record_name
    output.extension = extension
    output.wrann(write_fs=write_fs, write_dir=write_dir)


def wrann(
    record_name,
    extension,
    sample,
    symbol=None,
    subtype=None,
    chan=None,
    num=None,
    aux_note=None,
    label_store=None,
    fs=None,
    custom_labels=None,
    write_dir="",
):
    """Write a WFDB annotation file.

    Specify at least the following:

    - The record name of the WFDB record (record_name).
    - The annotation file extension (extension).
    - The annotation locations in samples relative to the beginning of
      the record (sample).
    - Either the numerical values used to store the labels.
      (`label_store`), or more commonly, the display symbols of each
      label (`symbol`).

    Parameters
    ----------
    record_name : str
        The string name of the WFDB record to be written (without any file
        extensions).
    extension : str
        The string annotation file extension.
    sample : ndarray
        A numpy array containing the annotation locations in samples relative to
        the beginning of the record. Floats are accepted if they are whole
        numbers.
    symbol : list, numpy array, optional
        The symbols used to display the annotation labels. List or numpy array.
        If this field is present, `label_store` must not be present.
    subtype : ndarray, optional
        A numpy array containing the marked class/category of each annotation.
    chan : ndarray, optional
        A numpy array containing the signal channel associated with each
        annotation.
    num : ndarray, optional
        A numpy array containing the labelled annotation number for each
        annotation.
    aux_note : list, optional
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation. Each string can have
        at most 255 characters, all in the Latin-1 character set.
    label_store : ndarray, optional
        A numpy array containing the integer values used to store the
        annotation labels. If this field is present, `symbol` must not be
        present.
    fs : int, float, optional
        The numerical sampling frequency of the record to be written to the file.
    custom_labels : pandas dataframe, optional
        The map of custom defined annotation labels used for this annotation, in
        addition to the standard WFDB annotation labels. Custom labels are
        defined by two or three fields:

        - The integer values used to store custom annotation labels in the file
          (optional).
        - Their short display symbols
        - Their long descriptions, or ``None`` when absent.

        This input argument may come in four formats:

        1. A pandas.DataFrame object with columns:
           ['label_store', 'symbol', 'description']
        2. A pandas.DataFrame object with columns: ['symbol', 'description']
           If this option is chosen, label_store values are automatically chosen.
        3. A list or tuple of tuple triplets, with triplet elements
           representing: (label_store, symbol, description).
        4. A list or tuple of tuple pairs, with pair elements representing:
           (symbol, description). If this option is chosen, label_store values
           are automatically chosen.

        If the `label_store` field is given for this function, and
        `custom_labels` is defined, `custom_labels` must contain `label_store`
        in its mapping. ie. it must come in format 1 or 3 above.
    write_dir : str, optional
        The local directory or cloud URI in which to write the annotation file.

    Returns
    -------
    N/A

    Notes
    -----
    This is a gateway function, written as a simple way to write WFDB annotation
    files without needing to explicity create an Annotation object. You may also
    create an Annotation object, manually set its attributes, and call its
    `wrann` instance method.

    Each annotation stored in a WFDB annotation file contains a sample field and
    a label field. All other fields may or may not be present.

    Examples
    --------
    >>> import wfdb
    >>> # Read an annotation as an Annotation object
    >>> annotation = wfdb.rdann('b001', 'atr', pn_dir='cebsdb')
    >>> # Write a copy of the annotation file
    >>> wfdb.wrann('b001', 'cpy', annotation.sample, annotation.symbol)

    """
    # Create Annotation object
    annotation = Annotation(
        record_name=record_name,
        extension=extension,
        sample=sample,
        symbol=symbol,
        subtype=subtype,
        chan=chan,
        num=num,
        aux_note=aux_note,
        label_store=label_store,
        fs=fs,
        custom_labels=custom_labels,
    )

    # Find out which input field describes the labels
    if symbol is None:
        if label_store is None:
            raise Exception(
                "Either the 'symbol' field or the 'label_store' field must be set"
            )
    else:
        if label_store is None:
            annotation.sym_to_aux()
        else:
            raise Exception(
                "Only one of the 'symbol' and 'label_store' fields may be input, for describing annotation labels"
            )

    # Perform field checks and write the annotation file
    annotation.wrann(write_fs=True, write_dir=write_dir)


def show_annotation_labels():
    """Display the standard WFDB annotation label mapping.

    Parameters
    ----------
    N/A

    Returns
    -------
    N/A

    Examples
    --------
    >>> from wfdb import show_annotation_labels
    >>> show_annotation_labels()

    """
    print(ann_label_table)


@deprecated_legacy_name("show_ann_labels", "show_annotation_labels")
def show_ann_labels():
    """Display the standard WFDB annotation label mapping.

    Deprecated legacy name for :func:`show_annotation_labels`.
    """
    show_annotation_labels()


def show_annotation_classes():
    """Display the standard WFDB annotation classes.

    Parameters
    ----------
    N/A

    Returns
    -------
    N/A

    Examples
    --------
    >>> from wfdb import show_annotation_classes
    >>> show_annotation_classes()

    """
    print(ann_class_table)


@deprecated_legacy_name("show_ann_classes", "show_annotation_classes")
def show_ann_classes():
    """Display the standard WFDB annotation classes.

    Deprecated legacy name for :func:`show_annotation_classes`.
    """
    show_annotation_classes()


_NON_ANNOTATION_EXTENSIONS = {".hea", ".dat", ".mat", ".csv", ".edf", ".wav"}


def _split_annotation_filename(path: str) -> tuple[str, str]:
    """Split a WFDB annotation filename into its stem and annotator."""
    stem, extension = os.path.splitext(path)
    if not stem or not extension.removeprefix("."):
        raise ValueError("path must include an annotation extension, such as '100.atr'")
    if re.fullmatch(r"\.[A-Za-z0-9][A-Za-z0-9_-]*", extension) is None:
        raise ValueError(f"{path!r} does not have a valid annotation extension")
    if extension.lower() in _NON_ANNOTATION_EXTENSIONS:
        raise ValueError(
            f"{path!r} has a non-annotation extension; "
            "pass an annotation file such as '100.atr'"
        )
    return stem, extension[1:]


def read_annotations(
    path: str | os.PathLike[str],
    *,
    annotator: str | None = None,
    start: int = 0,
    stop: int | None = None,
    relative_samples: bool = False,
    label_fields: list[str] | tuple[str, ...] | str | None = None,
    summarize_labels: bool = False,
) -> Annotation:
    """Read a WFDB annotation file using a file path and explicit options.

    This returns the same mutable ``Annotation`` as ``rdann``. The legacy
    reader retains its existing signature and behavior.

    Parameters
    ----------
    path : str or os.PathLike
        Local annotation filename, HTTP URL, supported cloud or ``physionet://`` URI,
        or ``.wfdb`` archive path or URI. A record stem is also accepted when
        ``annotator`` is supplied.
    annotator : str, optional
        Annotation extension, such as ``"atr"``. Required for an archive or
        record stem; otherwise inferred from the annotation filename. Common
        record and non-annotation file extensions are not inferred.
    start, stop : int, optional
        First and exclusive final sample index to read.
    relative_samples : bool, optional
        Return sample indices relative to ``start``.
    label_fields : list or tuple of str, or str, optional
        Annotation label fields to return: ``"symbol"``, ``"label_store"``,
        and/or ``"description"``. Defaults to ``"symbol"``.
    summarize_labels : bool, optional
        Include a summary table of the annotation labels.

    Returns
    -------
    Annotation
        The selected, mutable annotations.

    Notes
    -----
    If a requested symbol or description has no known mapping, the raw
    ``label_store`` codes are also retained for lossless writing. A custom
    type with no description has ``None`` for that field.

    """
    record._check_new_read_range(start, stop)
    path = os.fspath(path)
    if annotator is not None:
        if not isinstance(annotator, str):
            raise TypeError("annotator must be a string")
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", annotator) is None:
            raise ValueError(
                "annotator must be a non-empty extension containing only letters, "
                "digits, underscores, or hyphens"
            )

    if label_fields is None:
        label_fields = ["symbol"]
    elif isinstance(label_fields, str):
        label_fields = [label_fields]
    elif not isinstance(label_fields, (list, tuple)) or not label_fields:
        raise TypeError("label_fields must be a string or non-empty list of strings")
    if not all(isinstance(field, str) for field in label_fields):
        raise TypeError("label_fields must contain only strings")
    if not set(label_fields).issubset(ann_label_fields):
        raise ValueError(
            "label_fields must contain only 'symbol', 'label_store', or 'description'"
        )

    if annotator is None:
        if is_archive_path(path):
            raise ValueError("annotator is required for a .wfdb archive")
        path, annotator = _split_annotation_filename(path)
    elif not is_archive_path(path):
        stem, extension = os.path.splitext(path)
        if extension:
            if extension != "." + annotator:
                raise ValueError(
                    f"path ends in {extension} but annotator is {annotator!r}"
                )
            path = stem

    try:
        return rdann(
            path,
            annotator,
            sampfrom=start,
            sampto=stop,
            shift_samps=relative_samples,
            pn_dir=None,
            return_label_elements=label_fields,
            summarize_labels=summarize_labels,
        )
    except (TypeError, ValueError) as error:
        message = str(error)
        if message.startswith(("sampfrom ", "sampto ")):
            message = message.replace("sampfrom", "start").replace("sampto", "stop")
            raise type(error)(message) from error
        raise


# todo: return as df option?
@deprecated_legacy_name("rdann", "read_annotations")
@warn_deprecated_pn_dir
def rdann(
    record_name,
    extension,
    sampfrom=0,
    sampto=None,
    shift_samps=False,
    pn_dir=None,
    return_label_elements=["symbol"],
    summarize_labels=False,
):
    """Read the annotation file record_name.extension as an Annotation.

    Parameters
    ----------
    record_name : str or os.PathLike
        The record name of the WFDB annotation file. ie. for file '100.atr',
        record_name='100'. The path to the file can be a cloud URL. To read
        the annotation file from a local .wfdb archive, pass the path of
        the archive including the .wfdb extension (for example
        '100.wfdb' to read '100.atr' from the archive).
    extension : str
        The annotatator extension of the annotation file. ie. for  file
        '100.atr', extension='atr'.
    sampfrom : int, optional
        The first sample number for annotations to be returned.
    sampto : int, optional
        The sample number at which to stop: annotations before this sample
        are returned, as `rdrecord` and `rdsamp` return the samples before
        it. It must be greater than `sampfrom`. Leave it out to read to the
        end.
    shift_samps : bool, optional
        Specifies whether to return the sample indices relative to `sampfrom`
        (True), or sample 0 (False).
    pn_dir : str, optional
        Option used to stream data from Physionet. The PhysioNet database
        directory from which to find the required annotation file. eg. For
        record '100' in 'http://physionet.org/content/mitdb': pn_dir='mitdb'.
        Folders in the database may be given in `record_name`, in `pn_dir`,
        or split between them.
    return_label_elements : list, optional
        The label elements that are to be returned from reading the annotation
        file. A list with at least one of the following options: 'symbol',
        'label_store', 'description'.
    summarize_labels : bool, optional
        If True, assign a summary table of the set of annotation labels
        contained in the file to the 'contained_labels' attribute of the
        returned object. This table will contain the columns:
        ['label_store', 'symbol', 'description', 'n_occurrences'].

    Returns
    -------
    annotation : Annotation
        The Annotation object. Call help(wfdb.Annotation) for the attribute
        descriptions.

    Notes
    -----
    For every annotation, the file stores a sample and numeric label code.
    Other fields may take a default of 0 or None, or carry over their previous
    value. If a requested symbol or description has no known mapping, the raw
    ``label_store`` codes are also retained for lossless writing.

    Examples
    --------
    >>> import wfdb
    >>> ann = wfdb.rdann('100', 'atr', pn_dir='mitdb', sampto=300000)

    """
    record_name = os.fspath(record_name)
    is_archive = is_archive_path(record_name)
    if is_archive:
        record._check_archive_read_args(record_name, pn_dir)

    if pn_dir is not None:
        record_name, pn_dir = record._resolve_pn_dir(record_name, pn_dir)

    return_label_elements = check_read_inputs(sampfrom, sampto, return_label_elements)

    # Read the file in byte pairs
    if is_archive:
        filebytes, ann_record_name = _load_archive_byte_pairs(record_name, extension)
        ann_source = f"'{ann_record_name}.{extension}' in '{record_name}'"
    else:
        filebytes = load_byte_pairs(record_name, extension, pn_dir)
        ann_record_name = os.path.split(record_name)[1]
        ann_source = f"'{record_name}.{extension}'"

    # Get WFDB annotation fields from the file bytes
    try:
        sample, label_store, subtype, chan, num, aux_note = proc_ann_bytes(
            filebytes, sampto
        )
    except _TruncatedAnnotationFile as error:
        raise ValueError(
            f"annotation file {ann_source} is truncated: reading stopped at "
            f"byte {error.offset}, in the middle of an annotation"
        ) from None

    # Get the indices of annotations that hold definition information about
    # the entire annotation file, and other empty annotations to be removed.
    potential_definition_inds, rm_inds = get_special_inds(
        sample, label_store, aux_note, subtype
    )

    # Try to extract information describing the annotation file
    fs, custom_labels = interpret_defintion_annotations(
        potential_definition_inds, aux_note
    )

    # Remove annotations that do not store actual sample and label information
    sample, label_store, subtype, chan, num, aux_note = rm_empty_indices(
        rm_inds, sample, label_store, subtype, chan, num, aux_note
    )

    # Convert lists to numpy arrays dtype='int'
    label_store, subtype, chan, num = lists_to_int_arrays(
        label_store, subtype, chan, num
    )

    # Convert sample numbers to a numpy array of 'int64'
    sample = np.array(sample, dtype="int64")

    # Try to get fs from the header file if it is not contained in the
    # annotation file. A record does not need a header, but other errors (such
    # as network errors) are raised rather than leaving fs unset.
    if fs is None:
        try:
            rec = record.rdheader(record_name, pn_dir)
            fs = rec.fs
        except FileNotFoundError:
            pass

    # Create the annotation object
    annotation = Annotation(
        record_name=ann_record_name,
        extension=extension,
        sample=sample,
        label_store=label_store,
        subtype=subtype,
        chan=chan,
        num=num,
        aux_note=aux_note,
        fs=fs,
        custom_labels=custom_labels,
    )
    # Return custom labels as a DataFrame whichever label elements are kept.
    if custom_labels is not None:
        annotation.standardize_custom_labels()

    # Apply the desired index range
    if sampfrom > 0:
        annotation.apply_range(sampfrom=sampfrom, sampto=sampto)

    # If specified, obtain annotation samples relative to the starting
    # index
    if shift_samps and len(sample) > 0 and sampfrom:
        annotation.sample = annotation.sample - sampfrom

    # Get the set of unique label definitions contained in this
    # annotation
    if summarize_labels:
        annotation.get_contained_labels(inplace=True)

    # Set/unset the desired label values
    raw_label_store = annotation.label_store
    annotation.set_label_elements(return_label_elements)
    if annotation.label_store is None and any(
        values is not None and any(_is_missing_label(value) for value in values)
        for values in (annotation.symbol, annotation.description)
    ):
        annotation.label_store = raw_label_store

    return annotation


def check_read_inputs(sampfrom, sampto, return_label_elements):
    """Check if all the read inputs are valid.

    Parameters
    ----------
    sampfrom : int
        The first sample number for annotations to be returned.
    sampto : int
        The sample number at which to stop: only annotations before this
        sample are returned.
    return_label_elements : list, str
        The label elements that are to be returned from reading the annotation
        file. A list with at least one of the following options: 'symbol',
        'label_store', 'description'.

    Returns
    -------
    return_label_elements : list
        The label elements that are to be returned from reading the annotation
        file. A list with at least one of the following options: 'symbol',
        'label_store', 'description'.

    """
    if sampto is not None and sampto <= sampfrom:
        raise ValueError("sampto must be greater than sampfrom")
    if sampfrom < 0:
        raise ValueError("sampfrom must be a non-negative integer")

    if isinstance(return_label_elements, str):
        return_label_elements = [return_label_elements]

    if set.union(set(ann_label_fields), set(return_label_elements)) != set(
        ann_label_fields
    ):
        raise ValueError(
            "return_label_elements must be a list containing one or more of the following elements:",
            ann_label_fields,
        )

    return return_label_elements


class _TruncatedAnnotationFile(Exception):
    """Internal signal that an annotation file ended before it was complete.

    Carries the byte offset at which reading stopped so the caller, which knows
    the file name, can raise one clear error for every kind of truncation.
    """

    def __init__(self, offset):
        super().__init__(offset)
        self.offset = offset


def load_byte_pairs(record_name, extension, pn_dir):
    """Load the annotation file 1 byte at a time and arrange in pairs.

    Parameters
    ----------
    record_name : str
        The record name of the WFDB annotation file. ie. for file '100.atr',
        record_name='100'. The path to the file can be a cloud URL.
    extension : str
        The annotatator extension of the annotation file. ie. for  file
        '100.atr', extension='atr'.
    pn_dir : str
        Option used to stream data from Physionet. The PhysioNet database
        directory from which to find the required annotation file. eg. For
        record '100' in 'http://physionet.org/content/mitdb': pn_dir='mitdb'.

    Returns
    -------
    filebytes : ndarray
        The input filestream converted to an Nx2 array of unsigned bytes.

    """
    filename = record_name + "." + extension

    # local or cloud file
    if pn_dir is None:
        with _fsspec_open(filename, "rb") as f:
            raw = util.fromfile(f, "<u1")

    # PhysioNet file
    else:
        raw = download._stream_annotation(filename, pn_dir)

    if raw.size % 2:
        raise ValueError(
            f"annotation file '{filename}' is truncated: it is {raw.size} bytes "
            f"long, and annotation data is read in 2-byte pairs, so reading "
            f"stopped at byte {raw.size - 1}"
        )

    return raw.reshape([-1, 2])


def _load_archive_byte_pairs(archive_path, extension):
    """Load an annotation file from a .wfdb archive as pairs of bytes.

    The annotation file is named after the record's header file in the archive.

    Parameters
    ----------
    archive_path : str
        The path of the .wfdb archive.
    extension : str
        The annotator extension of the annotation file.

    Returns
    -------
    filebytes : ndarray
        The annotation file converted to an Nx2 array of unsigned bytes.
    record_name : str
        The name of the record that the annotation file belongs to.

    """
    with WFDBArchive(archive_path, mode="r") as archive:
        record_name = archive.header_file_name()[: -len(".hea")]
        with archive.open(f"{record_name}.{extension}") as f:
            raw = util.fromfile(f, "<u1")
    if raw.size % 2:
        raise ValueError(
            f"annotation file '{record_name}.{extension}' in '{archive_path}' is "
            f"truncated: it is {raw.size} bytes long, and annotation data is read "
            f"in 2-byte pairs, so reading stopped at byte {raw.size - 1}"
        )
    return raw.reshape([-1, 2]), record_name


def proc_ann_bytes(filebytes, sampto):
    """Get regular annotation fields from the annotation bytes.

    Parameters
    ----------
    filebytes : ndarray
        The input filestream converted to an Nx2 array of unsigned bytes.
    sampto : int
        The sample number at which to stop: only annotations before this
        sample are returned.

    Returns
    -------
    sample : ndarray
        A numpy array containing the annotation locations in samples relative to
        the beginning of the record.
    label_store : ndarray
        A numpy array containing the integer values used to store the
        annotation labels. If this field is present, `symbol` must not be
        present.
    subtype : ndarray
        A numpy array containing the marked class/category of each annotation.
    chan : ndarray
        A numpy array containing the signal channel associated with each
        annotation.
    num : ndarray
        A numpy array containing the labelled annotation number for each
        annotation.
    aux_note : list
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.

    """
    # Base annotation fields
    sample, label_store, subtype, chan, num, aux_note = [], [], [], [], [], []

    # Indexing Variables

    # Total number of sample from beginning of record. Annotation bytes
    # only store sample_diff
    sample_total = 0
    # A byte view yields Python ints without building a list for every pair,
    # including the pairs beyond the requested stop sample.
    pairs = memoryview(filebytes)
    # Byte pair index
    bpi = 0

    # Process annotations. Iterate across byte pairs.
    # Sequence for one ann is:
    # - SKIP pair (if any)
    # - samp + sym pair
    # - other pairs (if any)
    # The last byte pair of the file is 0 indicating eof.
    # Byte offset of the annotation being read. A file that ends part way
    # through one is reported where that annotation starts, not where the
    # read ran past the end.
    ann_start = 0
    try:
        while bpi < len(pairs) - 1:
            ann_start = bpi
            # Get the sample and label_store fields of the current annotation
            sample_diff, current_label_store, bpi = proc_core_fields(pairs, bpi)
            sample_total = sample_total + sample_diff
            sample.append(sample_total)
            label_store.append(current_label_store)

            # Process any other fields belonging to this annotation

            # Flags that specify whether the extra fields need to be updated
            update = {"subtype": True, "chan": True, "num": True, "aux_note": True}
            # Get the next label store value - it may indicate additional
            # fields for this annotation, or the values of the next annotation.
            current_label_store = pairs[bpi, 1] >> 2

            while current_label_store > 59:
                subtype, chan, num, aux_note, update, bpi = proc_extra_field(
                    current_label_store,
                    pairs,
                    bpi,
                    subtype,
                    chan,
                    num,
                    aux_note,
                    update,
                )

                current_label_store = pairs[bpi, 1] >> 2

            # Set defaults or carry over previous values if necessary
            subtype, chan, num, aux_note = update_extra_fields(
                subtype, chan, num, aux_note, update
            )

            if sampto and sample_total >= sampto:
                sample, label_store, subtype, chan, num, aux_note = rm_last(
                    sample, label_store, subtype, chan, num, aux_note
                )
                break
    except IndexError:
        raise _TruncatedAnnotationFile(ann_start * 2) from None

    return sample, label_store, subtype, chan, num, aux_note


def _to_signed_char(value):
    """Interpret a byte value (0-255) as a signed char."""
    return value - 256 if value > 127 else value


def proc_core_fields(filebytes, bpi):
    """Get the sample difference and store fields of the current annotation.

    Parameters
    ----------
    filebytes : memoryview
        An N by 2 view of the unsigned bytes in the annotation file.
    bpi : int
        The index to start the conversion.

    Returns
    -------
    sample_diff : int
        The sample difference.
    label_store : ndarray
        A numpy array containing the integer values used to store the
        annotation labels. If this field is present, `symbol` must not be
        present.
    bpi : int
        The index to start the conversion.

    """
    sample_diff = 0

    # The current byte pair will contain either the actual d_sample + annotation store
    # value, or 0 + SKIP.
    while filebytes[bpi, 1] >> 2 == 59:
        # 4 bytes storing dt
        skip_diff = (
            (filebytes[bpi + 1, 0] << 16)
            + (filebytes[bpi + 1, 1] << 24)
            + filebytes[bpi + 2, 0]
            + (filebytes[bpi + 2, 1] << 8)
        )

        # Data type is long integer (stored in two's complement).
        # Range -2**31 to 2**31 - 1
        if skip_diff > 2147483647:
            skip_diff = skip_diff - 4294967296

        sample_diff += skip_diff
        bpi = bpi + 3

    # Not a skip - it is the actual sample number + annotation type store value
    byte0, byte1 = filebytes[bpi, 0], filebytes[bpi, 1]
    label_store = byte1 >> 2
    sample_diff += byte0 + 256 * (byte1 & 3)
    bpi = bpi + 1

    return sample_diff, label_store, bpi


def proc_extra_field(label_store, filebytes, bpi, subtype, chan, num, aux_note, update):
    """Process extra fields belonging to the current annotation.

    Potential updated fields: subtype, chan, num, aux_note.

    Parameters
    ----------
    label_store : ndarray
        A numpy array containing the integer values used to store the
        annotation labels. If this field is present, `symbol` must not be
        present.
    filebytes : memoryview
        An N by 2 view of the unsigned bytes in the annotation file.
    bpi : int
        The index to start the conversion.
    subtype : ndarray
        A numpy array containing the marked class/category of each annotation.
    chan : ndarray
        A numpy array containing the signal channel associated with each
        annotation.
    num : ndarray
        A numpy array containing the labelled annotation number for each
        annotation.
    aux_note : list
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.
    update : dict
        The container of updated fields.

    Returns
    -------
    subtype : ndarray
        A numpy array containing the marked class/category of each annotation.
    chan : ndarray
        A numpy array containing the signal channel associated with each
        annotation.
    num : ndarray
        A numpy array containing the labelled annotation number for each
        annotation.
    aux_note : list
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.
    update : dict
        The container of updated fields.
    bpi : int
        The index to start the conversion.

    """
    # aux_note and sub are reset between annotations. chan and num copy over
    # previous value if missing.

    # SUB
    if label_store == 61:
        # sub is interpreted as signed char.
        subtype.append(_to_signed_char(filebytes[bpi, 0]))
        update["subtype"] = False
        bpi = bpi + 1
    # CHAN
    elif label_store == 62:
        # chan is interpreted as un_signed char
        chan.append(filebytes[bpi, 0])
        update["chan"] = False
        bpi = bpi + 1
    # NUM
    elif label_store == 60:
        # num is interpreted as signed char
        num.append(_to_signed_char(filebytes[bpi, 0]))
        update["num"] = False
        bpi = bpi + 1
    # aux_note
    elif label_store == 63:
        # length of aux_note string. Max 256? No need to check other bits of
        # second byte?
        aux_notelen = filebytes[bpi, 0]
        npairs = (aux_notelen + 1) // 2
        # The note occupies whole byte pairs, with padding for an odd length.
        aux_notebytes = filebytes[bpi + 1 : bpi + 1 + npairs].tobytes()
        aux_note.append(aux_notebytes[:aux_notelen].decode("latin-1"))
        update["aux_note"] = False
        bpi = bpi + 1 + npairs

    return subtype, chan, num, aux_note, update, bpi


def update_extra_fields(subtype, chan, num, aux_note, update):
    """Update the field if the current annotation did not provide a value.

    - aux_note and sub are set to default values if missing.
    - chan and num copy over previous value if missing.

    Parameters
    ----------
    subtype : ndarray
        A numpy array containing the marked class/category of each annotation.
    chan : ndarray
        A numpy array containing the signal channel associated with each
        annotation.
    num : ndarray
        A numpy array containing the labelled annotation number for each
        annotation.
    aux_note : list
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.
    update : dict
        The container of updated fields.

    Returns
    -------
    subtype : ndarray
        A numpy array containing the marked class/category of each annotation.
    chan : ndarray
        A numpy array containing the signal channel associated with each
        annotation.
    num : ndarray
        A numpy array containing the labelled annotation number for each
        annotation.
    aux_note : list
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.

    """
    if update["subtype"]:
        subtype.append(0)

    if update["chan"]:
        if chan == []:
            chan.append(0)
        else:
            chan.append(chan[-1])
    if update["num"]:
        if num == []:
            num.append(0)
        else:
            num.append(num[-1])

    if update["aux_note"]:
        aux_note.append("")

    return subtype, chan, num, aux_note


rx_fs = re.compile(rf"## time resolution: (?P<fs>{_NUMBER})")
rx_custom_label = re.compile(
    r"(?P<label_store>\d+) (?P<symbol>\S+)(?: (?P<description>.+))? ?"
)


def get_special_inds(sample, label_store, aux_note, subtype):
    """Get the indices of annotations to be removed from the annotation file.

    These are annotations that hold definition information about the entire annotation
    file, and other empty annotations.

    Note: There is no need to deal with SKIP annotations (label_store=59)
          which were already dealt with in proc_core_fields and hence not
          included here.

    Parameters
    ----------
    sample : ndarray
        A numpy array containing the annotation locations in samples relative to
        the beginning of the record.
    label_store : ndarray
        A numpy array containing the integer values used to store the
        annotation labels. If this field is present, `symbol` must not be
        present.
    aux_note : list
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.
    subtype : list
        The subtype of each annotation.

    Returns
    -------
    potential_definition_inds : set
        The indices to be used for annotation notes.
    rm_inds : set
        The indices to be removed.

    """
    # Definition annotations are the comment annotations at time 0, with a
    # subtype of 0, whose note starts with "#" or a type number. They end at
    # the first annotation that is not one, so later comments at time 0 are
    # annotations of the record.
    potential_definition_inds = set()
    for i, (ann_sample, ann_label, ann_subtype, note) in enumerate(
        zip(sample, label_store, subtype, aux_note)
    ):
        if not (
            ann_sample == 0
            and ann_label == 22
            and ann_subtype == 0
            and note
            and (note[0] == "#" or note[0] in "0123456789")
        ):
            break
        potential_definition_inds.add(i)

    # Other indices which are not actual annotations.
    notann_inds = np.where(label_store == np.int64(0))[0]

    rm_inds = potential_definition_inds.union(set(notann_inds))

    return potential_definition_inds, rm_inds


def interpret_defintion_annotations(potential_definition_inds, aux_note):
    """Try to extract annotation definition information from annotation notes.

    Information that may be contained:

    - fs - sample=0, label_state=22, aux_note='## time resolution: XXX'.
    - custom annotation label definitions.

    Parameters
    ----------
    potential_definition_inds : set
        The indices to be used for annotation notes.
    aux_note : list
        A list containing the auxiliary information string (or None for
        annotations without notes) for each annotation.

    Returns
    -------
    fs : int, float
        The sampling frequency of the record.
    custom_labels : pandas dataframe
        The custom annotation labels defined in the annotation file. Maps
        the relationship between the three label fields. The data type is a
        pandas DataFrame with three columns:
        ['label_store', 'symbol', 'description'].

    """
    fs = None
    custom_labels = []

    def parse_label(line):
        match = rx_custom_label.fullmatch(line.rstrip("\r\n")) if line else None
        if match is None:
            return None
        return (int(match["label_store"]), match["symbol"], match["description"])

    # The definitions are the first annotations of the file. A "T M D" type
    # definition applies whether or not it is inside a table, as in WFDB C.
    n_definitions = len(potential_definition_inds)
    i = 0
    while i < n_definitions:
        note = aux_note[i]
        if note == "## annotation type definitions":
            i += 1
            while i < len(aux_note) and aux_note[i] != "## end of definitions":
                label = parse_label(aux_note[i])
                if label is None:
                    raise ValueError(
                        f"Invalid custom annotation type definition line: "
                        f"{aux_note[i]!r}"
                    )
                custom_labels.append(label)
                i += 1
            if i == len(aux_note):
                raise ValueError("Missing '## end of definitions' line")
        elif note.startswith("#"):
            if fs is None:
                match = rx_fs.match(note)
                if match:
                    value = float(match["fs"])
                    if 0 < value < np.inf:
                        fs = int(value) if value.is_integer() else value
        else:
            # Outside a table, a note that is not a valid definition of a
            # type from 1 to 49 is ignored, as WFDB C ignores it.
            label = parse_label(note)
            if label is not None and 1 <= label[0] <= 49:
                custom_labels.append(label)
        i += 1

    if not custom_labels:
        custom_labels = None

    return fs, custom_labels


def rm_empty_indices(*args):
    """Remove unwanted list indices.

    Parameters
    ----------
    args : tuple
        First argument is the list of indices to remove. Other elements
        are the lists to trim.

    Returns
    -------
    list
        The remaining trimmed list.

    """
    rm_inds = args[0]

    if not rm_inds:
        return args[1:]

    keep_inds = [i for i in range(len(args[1])) if i not in rm_inds]

    return [[a[i] for i in keep_inds] for a in args[1:]]


def lists_to_int_arrays(*args):
    """Convert lists to numpy int arrays.

    Parameters
    ----------
    args : tuple
        Any number of lists to be converted.

    Returns
    -------
    numpy array
        The converted input list.

    """
    return [np.array(a, dtype="int") for a in args]


def rm_last(*args):
    """Remove the last index from each list.

    Parameters
    ----------
    args : tuple
        Any number of lists to be trimmed.

    Returns
    -------
    list
        The trimmed input list.

    """
    if len(args) == 1:
        return args[:-1]
    else:
        return [a[:-1] for a in args]
    return


def merge_annotations(
    first: Annotation,
    second: Annotation,
    *,
    start: int = 0,
    stop: int | None = None,
) -> Annotation:
    """Combine two annotations in a selected sample range.

    Samples from both inputs in ``[start, stop)`` are sorted together. Equal
    sample numbers retain their original order, with entries from ``first``
    before entries from ``second``. Duplicates are retained. The inputs are
    unchanged and no file is written. Use ``Annotation.write`` to save the
    result. The legacy ``mrgann`` interface is unchanged.

    Both inputs must describe the same record and sampling frequency when
    those fields are set. They must have compatible label fields and custom
    label definitions, so labels cannot silently change meaning. When one
    input lacks numeric label codes, known symbols or descriptions are used
    to fill them in.
    Optional channel, number, subtype, and note fields that are absent from
    one input use their WFDB defaults in the result.

    Parameters
    ----------
    first, second : Annotation
        Annotations to combine. The result uses the first annotation's
        extension, or the second's if the first has none.
    start : int, optional
        First sample number to include, default 0.
    stop : int, optional
        Exclusive final sample number. If None, include all later samples.

    Returns
    -------
    Annotation
        A new annotation containing the selected entries from both inputs.

    """
    if not isinstance(first, Annotation) or not isinstance(second, Annotation):
        raise TypeError("first and second must be Annotation objects")
    record._check_new_read_range(start, stop)

    for field in ("record_name", "fs"):
        left, right = getattr(first, field), getattr(second, field)
        if left is not None and right is not None and left != right:
            raise ValueError(f"first and second have different {field} values")

    left_labels = {
        field for field in ann_label_fields if getattr(first, field) is not None
    }
    right_labels = {
        field for field in ann_label_fields if getattr(second, field) is not None
    }
    if (
        not left_labels
        or not right_labels
        or left_labels.symmetric_difference(right_labels) - {"label_store"}
        or not (left_labels & right_labels)
    ):
        raise ValueError("first and second must have compatible label fields")

    def normalized_custom_labels(annotation):
        if annotation.custom_labels is None:
            return None
        temporary = copy.copy(annotation)
        temporary.custom_labels = copy.deepcopy(annotation.custom_labels)
        temporary.standardize_custom_labels()
        return tuple(
            sorted(
                (int(row.label_store), row.symbol, row.description)
                for row in temporary.custom_labels.itertuples(index=False)
            )
        )

    left_custom = normalized_custom_labels(first)
    right_custom = normalized_custom_labels(second)
    if left_custom != right_custom:
        raise ValueError("first and second must have the same custom labels")

    label_codes = None
    if left_labels != right_labels:
        label_map = ann_label_table.copy()
        if left_custom is not None:
            for code, symbol, description in left_custom:
                label_map.loc[code] = (code, symbol, description)
        label_codes = {
            field: dict(zip(label_map[field], label_map["label_store"]))
            for field in ("symbol", "description")
        }
        if left_custom is not None:
            for code, symbol, description in left_custom:
                label_codes["symbol"][symbol] = code
                label_codes["description"][description] = code

    selections = []
    for annotation in (first, second):
        samples = np.asarray(annotation.sample)
        if samples.size == 0:
            samples = samples.astype(np.int64)
        if samples.ndim != 1 or not np.issubdtype(samples.dtype, np.integer):
            raise TypeError("annotation samples must be a 1D integer array")
        if np.any(samples < 0):
            raise ValueError("annotation samples must be non-negative")
        if samples.size and np.max(samples) > np.iinfo(np.int64).max:
            raise ValueError("annotation samples exceed the supported range")
        samples = samples.astype(np.int64, copy=False)
        for field in (*ann_label_fields, "subtype", "chan", "num", "aux_note"):
            values = getattr(annotation, field)
            if values is not None and (
                np.ndim(values) != 1 or len(values) != len(samples)
            ):
                raise ValueError(f"{field} must have one value per annotation")
            if values is not None and field in (
                "label_store",
                "subtype",
                "chan",
                "num",
            ):
                array = np.asarray(values)
                if array.size and not np.issubdtype(array.dtype, np.integer):
                    raise TypeError(f"{field} must contain integers")
        selected = samples >= start
        if stop is not None:
            selected &= samples < stop
        selections.append((samples, np.flatnonzero(selected)))

    samples = np.concatenate([values[indices] for values, indices in selections])
    order = np.argsort(samples, kind="stable")
    samples = samples[order]

    fields = {}
    for field in (*ann_label_fields, "subtype", "chan", "num", "aux_note"):
        left, right = getattr(first, field), getattr(second, field)
        if left is None and right is None:
            fields[field] = None
            continue
        numeric = field in ("label_store", "subtype", "chan", "num")
        default = 0 if numeric else ""
        selected_values = []
        for annotation, values, (_, indices) in zip(
            (first, second), (left, right), selections
        ):
            if values is None:
                if field == "label_store":
                    for index in indices:
                        for source_field in ("symbol", "description"):
                            source = getattr(annotation, source_field)
                            if (
                                source is not None
                                and source[index] in label_codes[source_field]
                            ):
                                selected_values.append(
                                    label_codes[source_field][source[index]]
                                )
                                break
                        else:
                            raise ValueError(
                                "Cannot derive label_store from the available labels"
                            )
                else:
                    selected_values.extend([default] * len(indices))
            elif numeric:
                selected_values.extend(np.asarray(values)[indices].tolist())
            else:
                selected_values.extend(values[index] for index in indices)
        selected_values = [selected_values[index] for index in order]
        fields[field] = (
            np.asarray(selected_values, dtype=np.int64) if numeric else selected_values
        )

    return Annotation(
        record_name=first.record_name or second.record_name,
        extension=first.extension or second.extension,
        sample=samples,
        fs=first.fs if first.fs is not None else second.fs,
        custom_labels=copy.deepcopy(first.custom_labels),
        **fields,
    )


def mrgann(
    ann_file1,
    ann_file2,
    out_file_name="merged_ann.atr",
    merge_method="combine",
    chan1=-1,
    chan2=-1,
    start_ann=0,
    end_ann="e",
    record_only=True,
    verbose=False,
):
    """Merge two annotation files, returning an Annotation by default.

    This function reads a pair of annotation files (specified by `ann_file1` and
    `ann_file2`) for the specified record. Set `record_only=False` to write a
    third annotation file at `out_file_name`. The header (.hea) file should be
    included in the same directory as each annotation file so that the sampling
    rate can be read.
    Typical applications of `mrgann` include combining annotation files that apply to
    different signals within a multi-signal record, and replacing a segment of an
    annotation file with annotations from another file. For example, setting
    'merge_method' to 'combine' will simply blindly merge the annotation files for the
    specified 'start_ann' and 'end_ann' range while setting 'merge_method' to 'replace1'
    will replace the contents of the first file with the second in that specified range.
    Setting 'merge_method' to 'replace2' will replace the contents of the second file
    with the first in that specified range.

    Parameters
    ----------
    ann_file1 : str or os.PathLike
        The file path of the first annotation file (with extension included).
    ann_file2 : str or os.PathLike
        The file path of the second annotation file (with extension included).
    out_file_name : str or os.PathLike
        The name of the output file name (with extension included). The
        default is 'merged_ann.atr'.
    merge_method : string, optional
        The method used to merge the two annotation files. The default is
        'combine' which simply combines the two files along every attribute;
        duplicates will be preserved. Simultaneous annotations keep their
        original order, with those from the first file before those from the
        second. The other options are 'replace1' which replaces attributes of
        the first annotation file with attributes of the second for the
        desired time range, 'replace2' which does the same thing except
        switched (first file replaces second), and 'delete' which deletes all
        of the annotations in the desired time range.
    chan1 : int, optional
        Sets the value of `chan` for the first annotation file. The default is
        -1 which means to keep it the same.
    chan2 : int, optional
        Sets the value of `chan` for the second annotation file. The default
        is -1 which means to keep it the same.
    start_ann : float, int, string, optional
        The location (sample, time, etc.) to start the annotation filtering.
        If float, it will be interpreted as time in seconds. If int, it will
        be interpreted as sample number. If string, it will be interpreted
        as time formatted in HH:MM:SS format (the same as that in `wfdbtime`).
        The default is 0 to represent sample number 0. A value of 0.0 would
        represent 0 seconds instead.
    end_ann : float, int, string, optional
        The location (sample, time, etc.) to stop the annotation filtering.
        If float, it will be interpreted as time in seconds. If int, it will
        be interpreted as sample number. If string, it will be interpreted
        as time formatted in HH:MM:SS format (the same as that in `wfdbtime`).
        The default is 'e' to represent the end of the annotation.
    record_only : bool, optional
        Whether to only return the annotation information (True) or not
        (False). If False, this function will generate a WFDB-formatted
        annotation file. If True, it will return the object returned if that
        file was read with `rdann`.
    verbose : bool, optional
        Whether to print all the information read about each annotation file
        and the methodology for merging them (True) or not (False).

    Returns
    -------
    N/A : Annotation, optional
        If 'record_only' is set to True, then return the new WFDB-formatted
        annotation object which is the same as generated by the `rdann`
        output. Else, create the WFDB-formatted annotation file.

    """
    first_stem, first_extension = _split_annotation_filename(os.fspath(ann_file1))
    second_stem, second_extension = _split_annotation_filename(os.fspath(ann_file2))
    output_stem, output_extension = _split_annotation_filename(os.fspath(out_file_name))
    output_dir, output_record = os.path.split(output_stem)

    ann1 = rdann(first_stem, first_extension)
    ann2 = rdann(second_stem, second_extension)
    if ann1.fs != ann2.fs:
        raise Exception(
            "Annotation sample rates do not match up: samples "
            "can be aligned but final sample rate can not be "
            "determined"
        )
    # Apply the channel mapping if desired
    if chan1 != -1:
        if chan1 < -1:
            raise Exception("Invalid value for `chan1`: must be >= 0")
        ann1.chan = np.array([chan1] * ann1.ann_len)
    if chan2 != -1:
        if chan2 < -1:
            raise Exception("Invalid value for `chan2`: must be >= 0")
        ann2.chan = np.array([chan2] * ann2.ann_len)

    if start_ann == "e":
        raise Exception("Start time can not be set to the end of the record")
    if end_ann == 0:
        raise Exception("End time can not be set to the start of the record")

    samples = []
    for i, time in enumerate([start_ann, end_ann]):
        if time == "e":
            # End of annotation, set end sample to largest int, roughly
            sample = sys.maxsize
        else:
            if type(time) is int:
                # Sample number
                sample = time
            elif type(time) is float:
                # Time in seconds
                sample = int(time * ann1.fs)
            else:
                # HH:MM:SS format, loosely
                time_split = [t if t != "" else "0" for t in time.split(":")]
                if len(time_split) == 1:
                    seconds = float(time) % 60
                    minutes = int(float(time) // 60)
                    hours = int(float(time) // 60 // 60)
                elif len(time_split) == 2:
                    seconds = float(time_split[1])
                    minutes = int(time_split[0])
                    hours = 0
                elif len(time_split) == 3:
                    seconds = float(time_split[2])
                    minutes = int(time_split[1])
                    hours = int(time_split[0])
                if seconds >= 60:
                    raise Exception("Seconds not in correct format")
                if minutes >= 60:
                    raise Exception("Minutes not in correct format")
                total_seconds = hours * 60 * 60 + minutes * 60 + seconds
                if (i == 1) and (total_seconds == 0):
                    raise Exception(
                        "End time can not be set to the start of the record"
                    )
                sample = int(total_seconds * ann1.fs)
                if sample > max([max(ann1.sample), max(ann2.sample)]):
                    if i == 0:
                        raise Exception(
                            "Start time can not be set to the end of the record"
                        )
                    else:
                        print(
                            "'end_ann' greater than the highest "
                            "annotation... reverting to the highest "
                            "annotation"
                        )
        samples.append(sample)
    start_sample = samples[0]
    end_sample = samples[1]
    if verbose:
        print(f"Start sample: {start_sample}, end sample: {end_sample}")

    if (merge_method == "combine") or (merge_method == "delete"):
        if verbose:
            print("Combining the two files together")
        # The sample should never be empty but others can (though they
        # shouldn't be)
        both_sample = np.concatenate([ann1.sample, ann2.sample]).astype(np.int64)
        # Sort by sample, keeping the original order of simultaneous annotations
        sort_indices = np.argsort(both_sample, kind="stable")
        both_sample = both_sample[sort_indices]
        # Find where to filter the array
        if merge_method == "combine":
            sample_range = (both_sample >= start_sample) & (both_sample <= end_sample)
        if merge_method == "delete":
            sample_range = (both_sample < start_sample) | (both_sample > end_sample)
        index_range = np.where(sample_range)[0]
        both_sample = both_sample[sample_range]
        # Combine both annotation attributes
        ann_attr = {}
        blank_array = np.array([], dtype=np.int64)
        for cat in [
            "chan",
            "num",
            "subtype",
            "label_store",
            "symbol",
            "aux_note",
        ]:
            ann1_cat = ann1.__dict__[cat]
            ann2_cat = ann2.__dict__[cat]
            if cat in ["symbol", "aux_note"]:
                ann1_cat = ann1_cat if ann1_cat is not None else []
                ann2_cat = ann2_cat if ann2_cat is not None else []
                temp_cat = ann1_cat
                temp_cat.extend(ann2_cat)
                if len(temp_cat) == 0:
                    ann_attr[cat] = None
                else:
                    temp_cat = [temp_cat[i] for i in sort_indices]
                    ann_attr[cat] = [temp_cat[i] for i in index_range]
            else:
                ann1_cat = ann1_cat if ann1_cat is not None else blank_array
                ann2_cat = ann2_cat if ann2_cat is not None else blank_array
                temp_cat = np.concatenate([ann1_cat, ann2_cat]).astype(np.int64)
                if temp_cat.shape[0] == 0:
                    ann_attr[cat] = None
                else:
                    temp_cat = np.array([temp_cat[i] for i in sort_indices])
                    ann_attr[cat] = np.array([temp_cat[i] for i in index_range])

    elif (merge_method == "replace1") or (merge_method == "replace2"):
        if merge_method == "replace1":
            if verbose:
                print(
                    "Replacing the contents of the first file with the "
                    "contents of the second"
                )
            keep_ann = ann2
            remove_ann = ann1
        elif merge_method == "replace2":
            if verbose:
                print(
                    "Replacing the contents of the second file with the "
                    "contents of the first"
                )
            keep_ann = ann1
            remove_ann = ann2
        # Find where to filter the first array
        keep_sample_range = (keep_ann.sample >= start_sample) & (
            keep_ann.sample <= end_sample
        )
        keep_index_range = np.where(keep_sample_range)[0]
        # Find where to filter the second array
        remove_sample_range = (remove_ann.sample < start_sample) | (
            remove_ann.sample > end_sample
        )
        remove_index_range = np.where(remove_sample_range)[0]
        # The sample should never be empty but others can (though they
        # shouldn't be)
        keep_ann_sample = keep_ann.sample[keep_index_range]
        remove_ann_sample = remove_ann.sample[remove_index_range]
        both_sample = np.concatenate([keep_ann_sample, remove_ann_sample]).astype(
            np.int64
        )
        # Sort by sample, keeping the original order of simultaneous annotations
        sort_indices = np.argsort(both_sample, kind="stable")
        both_sample = both_sample[sort_indices]
        # Combine both annotation attributes
        ann_attr = {}
        blank_array = np.array([], dtype=np.int64)
        for cat in [
            "chan",
            "num",
            "subtype",
            "label_store",
            "symbol",
            "aux_note",
        ]:
            keep_cat = keep_ann.__dict__[cat]
            remove_cat = remove_ann.__dict__[cat]
            if cat in ["symbol", "aux_note"]:
                keep_cat = (
                    [keep_cat[i] for i in keep_index_range]
                    if keep_cat is not None
                    else []
                )
                remove_cat = (
                    [remove_cat[i] for i in remove_index_range]
                    if remove_cat is not None
                    else []
                )
                temp_cat = keep_cat
                temp_cat.extend(remove_cat)
                if len(temp_cat) == 0:
                    ann_attr[cat] = None
                else:
                    ann_attr[cat] = [temp_cat[i] for i in sort_indices]
            else:
                keep_cat = (
                    np.array([keep_cat[i] for i in keep_index_range])
                    if keep_cat is not None
                    else blank_array
                )
                remove_cat = (
                    np.array([remove_cat[i] for i in remove_index_range])
                    if remove_cat is not None
                    else blank_array
                )
                temp_cat = np.concatenate([keep_cat, remove_cat]).astype(np.int64)
                if temp_cat.shape[0] == 0:
                    ann_attr[cat] = None
                else:
                    ann_attr[cat] = np.array([temp_cat[i] for i in sort_indices])
    else:
        raise Exception(
            "Invalid value for 'merge_method': options are "
            "'combine', 'replace1', and 'replace2'"
        )

    if record_only:
        if verbose:
            print("Returning Annotation object")
        return Annotation(
            record_name=output_record,
            extension=output_extension,
            sample=both_sample,
            symbol=ann_attr["symbol"],
            subtype=ann_attr["subtype"],
            chan=ann_attr["chan"],
            num=ann_attr["num"],
            aux_note=ann_attr["aux_note"],
            label_store=ann_attr["label_store"],
            fs=ann1.fs,
        )
    else:
        if verbose:
            print(f"Creating annotation file called: {out_file_name}")
        wrann(
            output_record,
            output_extension,
            sample=both_sample,
            symbol=ann_attr["symbol"],
            subtype=ann_attr["subtype"],
            chan=ann_attr["chan"],
            num=ann_attr["num"],
            aux_note=ann_attr["aux_note"],
            label_store=ann_attr["label_store"],
            fs=ann1.fs,
            write_dir=output_dir,
        )


def format_ann_from_df(df_in):
    """Convert a dataframe of onsets, durations and descriptions to annotations.

    Parameters
    ----------
    df_in : Pandas dataframe
        Contains all the information needed to create WFDB-formatted
        annotations. Of the form:
            onset,duration,description
            onset_1,duration_1,description_1
            onset_2,duration_2,description_2
            ...,...,...

    Returns
    -------
    N/A : Pandas dataframe
        The WFDB-formatted input dataframe.

    """
    # Create two separate dataframes for the start and end annotation
    # then remove them from the original
    df_start = df_in[df_in["duration"] > 0]
    df_end = df_in[df_in["duration"] > 0]
    # Events without a duration are single annotations too. Blank rows have
    # neither a duration nor an onset, and are dropped
    no_duration = df_in["duration"].isna() & df_in["onset"].notna()
    df_trunc = df_in[(df_in["duration"] == 0) | no_duration]
    # Append parentheses at the start for annotation start and end for
    # annotation end
    df_start["description"] = "(" + df_start["description"].astype(str)
    df_end["description"] = df_end["description"].astype(str) + ")"
    # Add the duration time to the onset for the end annotation to convert
    # to single time annotations only
    df_end["onset"] = df_end["onset"] + df_end["duration"]
    # Concatenate all of the dataframes
    df_out = pd.concat([df_trunc, df_start, df_end], ignore_index=True)
    # Make sure the sorting is correct
    df_out["col_index"] = df_out.index
    return df_out.sort_values(["onset", "col_index"])


## ------------- Annotation Field Specifications ------------- ##


"""
WFDB field specifications for each field. The indexes are the field
names.

Notes
-----
In the original WFDB package, certain fields have default values, but
not all of them. Some attributes need to be present for core
functionality, ie. baseline, whereas others are not essential, yet have
defaults, ie. base_time.

This inconsistency has likely resulted in the generation of incorrect
files, and general confusion. This library aims to make explicit,
whether certain fields are present in the file, by setting their values
to None if they are not written in, unless the fields are essential, in
which case an actual default value will be set.

The read vs write default values are different for 2 reasons:
1. We want to force the user to be explicit with certain important
   fields when writing WFDB records fields, without affecting
   existing WFDB headers when reading.
2. Certain unimportant fields may be dependencies of other
   important fields. When writing, we want to fill in defaults
   so that the user doesn't need to. But when reading, it should
   be clear that the fields are missing.

"""
# Allowed types of each Annotation object attribute.
ALLOWED_TYPES = {
    "record_name": (str),
    "extension": (str),
    "sample": (np.ndarray,),
    "symbol": (list, np.ndarray),
    "subtype": (np.ndarray,),
    "chan": (np.ndarray,),
    "num": (np.ndarray,),
    "aux_note": (list, np.ndarray),
    "fs": _header.float_types,
    "label_store": (np.ndarray,),
    "description": (list, np.ndarray),
    "custom_labels": (pd.DataFrame, list, tuple),
    "contained_labels": (pd.DataFrame, list, tuple),
}


# Sample numbers written to annotation files must be below this. Above it,
# float64 cannot represent every integer, and a file would need millions of
# SKIP elements, each covering at most 2**31 - 1 samples.
MAX_ANNOTATION_SAMPLE = 2**53


def _check_whole_numbers(values, field):
    """Raise ValueError unless a numeric array holds only whole numbers.

    NaN and infinity are rejected before rounding, so that no floating-point
    warning is raised for them. Object arrays may hold any type of number;
    converting each to a Python integer must not change its value. Range
    limits are checked separately for each field.
    """
    message = f"The '{field}' field must only contain whole numbers"
    if np.issubdtype(values.dtype, np.floating):
        if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
            raise ValueError(message)
    elif values.dtype == object:
        for value in values:
            try:
                whole = int(value) == value
            except (TypeError, ValueError, OverflowError):
                whole = False
            if not whole:
                raise ValueError(message)


# How each field's allowed types are described in error messages
_FIELD_TYPE_NAMES = {
    "record_name": "a string",
    "extension": "a string",
    "sample": "a one-dimensional NumPy array",
    "symbol": "a list or NumPy array of strings",
    "subtype": "a one-dimensional NumPy array",
    "chan": "a one-dimensional NumPy array",
    "num": "a one-dimensional NumPy array",
    "aux_note": "a list or NumPy array of strings",
    "fs": "a number",
    "label_store": "a one-dimensional NumPy array",
    "description": "a list or NumPy array of strings",
    "custom_labels": "a pandas DataFrame, list, or tuple",
    "contained_labels": "a pandas DataFrame, list, or tuple",
}

str_types = (str, np.str_)

# Elements of the annotation label
ann_label_fields = ("label_store", "symbol", "description")


class AnnotationClass:
    """Describes the annotations.

    Attributes
    ----------
    extension : str
        The file extension of the annotation.
    description : str
        The description provided with the annotation.
    human_reviewed : bool
        Whether the annotation was human-reviewed (True) or not (False).

    """

    def __init__(self, extension, description, human_reviewed):
        self.extension = extension
        self.description = description
        self.human_reviewed = human_reviewed


ann_classes = [
    AnnotationClass("atr", "Reference ECG annotations", True),
    AnnotationClass("blh", "Human reviewed beat labels", True),
    AnnotationClass("blm", "Machine beat labels", False),
    AnnotationClass("alh", "Human reviewed alarms", True),
    AnnotationClass("alm", "Machine alarms", False),
    AnnotationClass("qrsc", "Human reviewed QRS detections", True),
    AnnotationClass("qrs", "Machine QRS detections", False),
    AnnotationClass("bph", "Human reviewed BP beat detections", True),
    AnnotationClass("bpm", "Machine BP beat detections", False),
    # AnnotationClass('alh', 'Human reviewed BP alarms', True),
    # AnnotationClass('alm', 'Machine BP alarms', False),
    # separate ECG and other signal category alarms?
    # Can we use signum to determine the channel it was triggered off?
    # ppg alarms?
    # eeg alarms?
]

ann_class_table = pd.DataFrame(
    {
        "extension": [ac.extension for ac in ann_classes],
        "description": [ac.description for ac in ann_classes],
        "human_reviewed": [ac.human_reviewed for ac in ann_classes],
    }
)
ann_class_table = ann_class_table.set_index(
    keys=pd.Index(ann_class_table["extension"].values),
)
ann_class_table = ann_class_table[["extension", "description", "human_reviewed"]]


# Individual annotation labels
class AnnotationLabel:
    """Describes the individual annotation labels.

    Attributes
    ----------
    label_store : int
        The value used to store the labels.
    symbol : str
        The shortened version of the annotation label abbreviation.
    short_description : str
        The shortened version of the description provided with the annotation.
    description : str
        The description provided with the annotation.

    """

    def __init__(self, label_store, symbol, short_description, description):
        self.label_store = label_store
        self.symbol = symbol
        self.short_description = short_description
        self.description = description

    def __str__(self):
        return (
            str(self.label_store)
            + ", "
            + str(self.symbol)
            + ", "
            + str(self.short_description)
            + ", "
            + str(self.description)
        )


is_qrs = [
    False,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,
    True,  # 0 - 9
    True,
    True,
    True,
    True,
    False,
    False,
    False,
    False,
    False,
    False,  # 10 - 19
    False,
    False,
    False,
    False,
    False,
    True,
    False,
    False,
    False,
    False,  # 20 - 29
    True,
    True,
    False,
    False,
    True,
    True,
    False,
    False,
    True,
    False,  # 30 - 39
    False,
    True,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,  # 40 - 49
]

ann_labels = [
    AnnotationLabel(0, " ", "NOTANN", "Not an actual annotation"),
    AnnotationLabel(1, "N", "NORMAL", "Normal beat"),
    AnnotationLabel(2, "L", "LBBB", "Left bundle branch block beat"),
    AnnotationLabel(3, "R", "RBBB", "Right bundle branch block beat"),
    AnnotationLabel(4, "a", "ABERR", "Aberrated atrial premature beat"),
    AnnotationLabel(5, "V", "PVC", "Premature ventricular contraction"),
    AnnotationLabel(6, "F", "FUSION", "Fusion of ventricular and normal beat"),
    AnnotationLabel(7, "J", "NPC", "Nodal (junctional) premature beat"),
    AnnotationLabel(8, "A", "APC", "Atrial premature contraction"),
    AnnotationLabel(9, "S", "SVPB", "Premature or ectopic supraventricular beat"),
    AnnotationLabel(10, "E", "VESC", "Ventricular escape beat"),
    AnnotationLabel(11, "j", "NESC", "Nodal (junctional) escape beat"),
    AnnotationLabel(12, "/", "PACE", "Paced beat"),
    AnnotationLabel(13, "Q", "UNKNOWN", "Unclassifiable beat"),
    AnnotationLabel(14, "~", "NOISE", "Signal quality change"),
    # AnnotationLabel(15, None, None, None),
    AnnotationLabel(16, "|", "ARFCT", "Isolated QRS-like artifact"),
    # AnnotationLabel(17, None, None, None),
    AnnotationLabel(18, "s", "STCH", "ST change"),
    AnnotationLabel(19, "T", "TCH", "T-wave change"),
    AnnotationLabel(20, "*", "SYSTOLE", "Systole"),
    AnnotationLabel(21, "D", "DIASTOLE", "Diastole"),
    AnnotationLabel(22, '"', "NOTE", "Comment annotation"),
    AnnotationLabel(23, "=", "MEASURE", "Measurement annotation"),
    AnnotationLabel(24, "p", "PWAVE", "P-wave peak"),
    AnnotationLabel(25, "B", "BBB", "Left or right bundle branch block"),
    AnnotationLabel(26, "^", "PACESP", "Non-conducted pacer spike"),
    AnnotationLabel(27, "t", "TWAVE", "T-wave peak"),
    AnnotationLabel(28, "+", "RHYTHM", "Rhythm change"),
    AnnotationLabel(29, "u", "UWAVE", "U-wave peak"),
    AnnotationLabel(30, "?", "LEARN", "Learning"),
    AnnotationLabel(31, "!", "FLWAV", "Ventricular flutter wave"),
    AnnotationLabel(32, "[", "VFON", "Start of ventricular flutter/fibrillation"),
    AnnotationLabel(33, "]", "VFOFF", "End of ventricular flutter/fibrillation"),
    AnnotationLabel(34, "e", "AESC", "Atrial escape beat"),
    AnnotationLabel(35, "n", "SVESC", "Supraventricular escape beat"),
    AnnotationLabel(36, "@", "LINK", "Link to external data (aux_note contains URL)"),
    AnnotationLabel(37, "x", "NAPC", "Non-conducted P-wave (blocked APB)"),
    AnnotationLabel(38, "f", "PFUS", "Fusion of paced and normal beat"),
    AnnotationLabel(39, "(", "WFON", "Waveform onset"),
    AnnotationLabel(40, ")", "WFOFF", "Waveform end"),
    AnnotationLabel(41, "r", "RONT", "R-on-T premature ventricular contraction"),
    # AnnotationLabel(42, None, None, None),
    # AnnotationLabel(43, None, None, None),
    # AnnotationLabel(44, None, None, None),
    # AnnotationLabel(45, None, None, None),
    # AnnotationLabel(46, None, None, None),
    # AnnotationLabel(47, None, None, None),
    # AnnotationLabel(48, None, None, None),
    # AnnotationLabel(49, None, None, None),
]

ann_label_table = pd.DataFrame(
    {
        "label_store": np.array([al.label_store for al in ann_labels], dtype="int"),
        "symbol": [al.symbol for al in ann_labels],
        "description": [al.description for al in ann_labels],
    }
)
ann_label_table = ann_label_table.set_index(ann_label_table["label_store"].values)
ann_label_table = ann_label_table[["label_store", "symbol", "description"]]
