WFDB Specification
------------------

WFDB Python follows version 2.0.0 of the `WFDB specification`_
(`doi:10.5281/zenodo.25670386`_), an open description of the WFDB format: its
records, header files (in the classic and JSON encodings), signal files,
annotation files and ``.wfdb`` record archives. The specification
is based on the WFDB Applications Guide and on the behaviour of the WFDB
Software Package up to version 10.7, and lists the few places where it
differs from them in `Differences from the WFDB Application Guide`_.

**Reading.** The specification comes with test records: small records, each
paired with the values that a reader should produce from it. WFDB Python's
tests read every test record of version 2.0.0, and check that it gives those
values. The
`implementation report`_ compares the features that WFDB Python and the
WFDB Software Package support.

**Writing.** WFDB Python rejects values that the specification does not
allow, such as a record name of more than 50 characters or an empty units
string, rather than write a record that other software cannot read.

Earlier documentation
~~~~~~~~~~~~~~~~~~~~~

The WFDB format was previously documented in the WFDB Applications Guide,
which the specification replaces:

* `WFDB Software Package`_
* `WFDB Applications Guide`_
* `WFDB Header Specifications`_
* `WFDB Signal Specifications`_
* `WFDB Annotation Specifications`_

.. _WFDB specification: https://github.com/wfdb/wfdb-spec/tree/v2.0.0
.. _doi\:10.5281/zenodo.25670386: https://doi.org/10.5281/zenodo.25670386
.. _Differences from the WFDB Application Guide: https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/appendices/differences.md
.. _implementation report: https://github.com/wfdb/wfdb-spec/blob/main/IMPLEMENTATIONS.md
.. _WFDB Software Package: https://physionet.org/content/wfdb/
.. _WFDB Applications Guide: https://physionet.org/physiotools/wag/
.. _WFDB Header Specifications: https://physionet.org/physiotools/wag/header-5.htm
.. _WFDB Signal Specifications: https://physionet.org/physiotools/wag/signal-5.htm
.. _WFDB Annotation Specifications: https://physionet.org/physiotools/wag/annot-5.htm
