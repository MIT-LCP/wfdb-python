**Use less memory when reading multi-segment records**
  ``read_record`` now copies each segment into the combined result before
  reading the next, so it no longer holds all the decoded segments at once.
