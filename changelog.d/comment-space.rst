**Keep the space after ``#`` in header comments**
  A comment is now all the text after the ``#``, as the WFDB specification
  says. Readers used to drop one leading space, so a header line
  ``# Age: 63`` gave the comment ``"Age: 63"`` and now gives ``" Age: 63"``.
  Call ``strip()`` on a comment if you don't want the space.
