if pip index versions tensordict | tail -n +1 | grep -q '0.2.1'; then
    pip install tensordict==0.2.1
else
    pip install "tensordict @ git+https://github.com/pytorch/tensordict.git@c3caa7612275306ce72697a82d5252681ddae0ab"
fi
if pip index versions tensordict | tail -n +1 | grep -q '0.2.1'; then
    pip install torchrl==0.2.1
else
    pip install "torchrl @ git+https://github.com/pytorch/rl.git@1bb192e0f3ad9e7b8c6fa769bfa3bb9d82ca4f29"
fi