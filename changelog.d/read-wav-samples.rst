**Read .wav samples as stored**
  ``read_wav`` now returns the samples of a .wav file unchanged, as ``wav2mit``
  does. It divided 16-bit samples by 32, and read 8-bit samples two at a time.
