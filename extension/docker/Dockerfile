# Extension image for the final project. Adds 4-bit weight loading to the midterm image.
# The midterm image (openvla-oft-libero:repro) is left untouched.
FROM openvla-oft-libero:repro

# bitsandbytes: 4-bit and 8-bit weight storage for nn.Linear layers.
# accelerate 1.1.0: newer versions crash when a quantized model is dispatched
# ("`.to` is not supported for 4-bit or 8-bit bitsandbytes models"), see openvla-oft issue #30.
RUN pip install "bitsandbytes==0.43.1" "accelerate==1.1.0"
