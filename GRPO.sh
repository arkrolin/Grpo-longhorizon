source /root/autodl-tmp/Grpo-longhorizon/.venv/bin/activate
  export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=1
  export VLLM_USE_V1=1 HF_HUB_OFFLINE=1 OPENAI_API_KEY=dummy

  cd /root/autodl-tmp/Grpo-longhorizon
  nohup python -m verl.trainer.main_ppo \
      --config-path="$(pwd)/configs/train/mock" \
      --config-name=mock_grpo \
      > experiments/vanilla_mock/training.log 2>&1 &
  disown
  tail -f experiments/vanilla_mock/training.log