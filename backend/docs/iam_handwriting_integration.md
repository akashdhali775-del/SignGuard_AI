# IAM Handwriting OCR Integration

## Endpoint

`POST /api/recognition/handwriting` accepts one PNG or JPEG image of a handwritten word (maximum 5 MB). A successful response contains the greedy CTC transcription and marks both preprocessing and accuracy status as experimental.

## Model and decoding

The endpoint uses the existing `backend/artifacts/handwriting/iam_crnn_restored.weights.h5` checkpoint and `iam_vocabulary.json`. It builds the previously strictly loaded nested model: outer image wrapper, inner Functional model, 32/64/128 convolution filters, two 2×2 pooling layers, permutation/reshape, bidirectional 128-unit LSTM, dropout, and 77-class softmax output. Startup performs strict default Keras weight loading and checks the expected `(None, 64, 256, 1)` input, `(None, 64, 77)` output, and 14 model variables. Vocabulary class 0 is the CTC blank; indices 1–76 map to the 76 characters.

Greedy CTC decoding uses blank index 0 and merges repeated labels, matching the existing experimental IAM evaluator.

## Experimental limitations

Uploaded images are decoded as grayscale, directly resized to 256×64 with OpenCV `INTER_AREA`, and scaled to float32 `[0,1]`. This copies the experimental evaluator's preprocessing. The original training preprocessing was not recovered. Some unweighted graph settings in the reconstructed architecture are dimension-compatible candidates rather than independently confirmed original settings. The endpoint has not been validated to production accuracy; successful inference is not evidence of accuracy. Do not interpret output as a production-validated transcription.
