# Writer byte fixtures

These files were generated from the wfdb 5.17.0 release commit
`9a4bc608a531b774f28096136b2237b7aaed1504`, before removing the
temporary encoder paths in #866. Each case in
`tests/test_writer_byte_fixtures.py` writes a small record and compares every
output header and signal file byte for byte with the checked-in files.

The cases cover digital gaps in formats 16 and 212, expanded channels with
different samples per frame, calculated physical calibration and format
inference, raw and aligned skew, a flattened multi-segment write, a
variable-layout master header, and a `.wfdb` archive. The archive case compares
member bytes because ZIP container timestamps can vary between writes.

Additional cases pin counter frequency, fractional sampling frequency,
base counter, comments, formats 32/508/516/524 in both layouts, and equivalent
or stale declared checksums. Fixed error tests in the same test module cover
omitted and partial checksums and invalid single- and multi-segment headers.
The `legacy_*` cases pin the public `Record.wrsamp` path for physical values
with calculated calibration, expanded digital values, and a byte offset, plus
the public `MultiRecord.wrsamp` path for a fixed-layout master. They were
generated with the same 5.17.0 commit as the other cases.

They were generated on this branch, before any source changes, with:

```sh
PYTHONPATH=src python tests/test_writer_byte_fixtures.py --generate
```

The generator refuses to overwrite existing fixture directories. Keep these
bytes fixed while changing the encoder; update them only for an intentional,
reviewed output change.

To add a case later, add its writer function to `test_writer_byte_fixtures.py`,
then copy that test file into a checkout of `v5.17.0` and generate the case
there. Copy the resulting fixture directory into the new PR. Do not generate
reference bytes from a branch containing encoder changes: that would make the
test compare the new encoder against its own output.
