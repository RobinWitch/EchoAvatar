#!/usr/bin/env bash
# Launch EchoAvatar Body-Part Motion PPO (GAE + Critic) post-training via verl.
# Run from the EchoAvatar repository root:
#   CUDA_VISIBLE_DEVICES=0 bash rl/run_ppo.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/output/qwen2.5_0.5b-stage2-body_g_d/epoch_199}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${PROJECT_ROOT}/datasets/rl_audio/train.parquet}"
VAL_DATA_PATH="${VAL_DATA_PATH:-${PROJECT_ROOT}/datasets/rl_audio/test.parquet}"

VQVAE_DIR="${VQVAE_DIR:-${PROJECT_ROOT}/ckpts/body_rvqvae}"
MOTION_TOKENIZER_CKPT_LOWER="${MOTION_TOKENIZER_CKPT_LOWER:-${VQVAE_DIR}/RVQVAE_PoolingMLP_bp_lower_nb-code_512_commit-0.5_loss-pos-l1-0.02_loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_dropout-0_num_quantizers-6_lookback-15/net_65000.pth}"
MOTION_TOKENIZER_CKPT_UPPER="${MOTION_TOKENIZER_CKPT_UPPER:-${VQVAE_DIR}/RVQVAE_PoolingMLP_bp_upper_nb-code_512_commit-0.5_loss-pos-l1-0.02_loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_dropout-0_num_quantizers-6_lookback-15/net_54000.pth}"
MOTION_TOKENIZER_CKPT_HANDS="${MOTION_TOKENIZER_CKPT_HANDS:-${VQVAE_DIR}/RVQVAE_PoolingMLP_bp_hands_nb-code_512_commit-0.5_loss-pos-l1-0.02_loss-pos-vel-l1-0.2_loss-pos-acc-l1-0.2_loss-trans-vel-l1_smooth-10_depth-3_loss-foot-contact-label-l1-0.3_loss-foot-pos-l1-0.05_dropout-0_num_quantizers-6_lookback-15/net_60000.pth}"

AUDIO_MOTION_CLIP_CKPT="${AUDIO_MOTION_CLIP_CKPT:-${PROJECT_ROOT}/output_audio_motion_clip/full_train/checkpoint_best.pt}"
AUDIO_MOTION_CLIP_BEATS_CKPT="${AUDIO_MOTION_CLIP_BEATS_CKPT:-${PROJECT_ROOT}/ckpts/beats/BEATs_iter3_plus_AS2M.pt}"
MOTION_QUALITY_REWARD_CKPT_PATH="${MOTION_QUALITY_REWARD_CKPT_PATH:-${PROJECT_ROOT}/output_reward_model/MotionRewardModel_depth-4_dim-512_lr-0.0001_bs-64/net_best.pth}"

DIM_POSE=531
SIMILARITY_WEIGHT="${SIMILARITY_WEIGHT:-1.0}"
MOTION_QUALITY_WEIGHT="${MOTION_QUALITY_WEIGHT:-0.3}"

export MOTION_DIM_POSE=${DIM_POSE}
export MOTION_NB_CODE=512
export MOTION_RVQ_NUM=6
export MOTION_VOCAB_START_INDEX=156690
export MOTION_ENABLE_CYCLIC_PROCESSOR_BP=1
export MOTION_MEAN_STD_PATH="${MOTION_MEAN_STD_PATH:-${PROJECT_ROOT}/stats/body_mean_std_30fps.npy}"
export MOTION_META_INFO_PATH="${MOTION_META_INFO_PATH:-${PROJECT_ROOT}/stats/zm_meta_info.npz}"
export ECHOAVATAR_RL_DIR="${SCRIPT_DIR}"
export ECHOAVATAR_GRPO_DIR="${SCRIPT_DIR}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-640}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-3600}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-540}"
ROLLOUT_N="${ROLLOUT_N:-1}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-15}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.01}"
CRITIC_LR="${CRITIC_LR:-1e-5}"

python3 "${SCRIPT_DIR}/train_motion_rl.py" \
    algorithm.adv_estimator=gae \
    algorithm.gamma=1.0 \
    algorithm.lam=1.0 \
    trainer.val_before_train=True \
    data.train_files="${TRAIN_DATA_PATH}" \
    data.val_files="${VAL_DATA_PATH}" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.val_batch_size=${VAL_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.custom_cls.path="${SCRIPT_DIR}/custom_dataset.py" \
    data.custom_cls.name=RandomSystemPromptDataset \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.checkpoint.save_contents='["model","optimizer","extra","hf_model"]' \
    actor_rollout_ref.actor.checkpoint.load_contents='["model","optimizer","extra"]' \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    critic.optim.lr=${CRITIC_LR} \
    critic.optim.lr_warmup_steps_ratio=0.05 \
    critic.model.path="${MODEL_PATH}" \
    critic.model.use_remove_padding=True \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=16 \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    critic.grad_clip=1.0 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='echoavatar_motion_ppo' \
    trainer.experiment_name="motion_ppo_bp_sim${SIMILARITY_WEIGHT}_mq${MOTION_QUALITY_WEIGHT}_n${ROLLOUT_N}_kl${KL_LOSS_COEF}" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=3 \
    trainer.max_actor_ckpt_to_keep=30 \
    trainer.test_freq=3 \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    custom_reward_function.path="${SCRIPT_DIR}/reward_function.py" \
    custom_reward_function.name=compute_combined_similarity_velocity_reward \
    +custom_reward_function.reward_kwargs.ckpt_path_lower="${MOTION_TOKENIZER_CKPT_LOWER}" \
    +custom_reward_function.reward_kwargs.ckpt_path_upper="${MOTION_TOKENIZER_CKPT_UPPER}" \
    +custom_reward_function.reward_kwargs.ckpt_path_hands="${MOTION_TOKENIZER_CKPT_HANDS}" \
    +custom_reward_function.reward_kwargs.nb_code=${MOTION_NB_CODE} \
    +custom_reward_function.reward_kwargs.use_motion_rvq_num=${MOTION_RVQ_NUM} \
    +custom_reward_function.reward_kwargs.motion_vocab_start_index=${MOTION_VOCAB_START_INDEX} \
    +custom_reward_function.reward_kwargs.dim_pose=${DIM_POSE} \
    +custom_reward_function.reward_kwargs.audio_motion_clip_ckpt_path="${AUDIO_MOTION_CLIP_CKPT}" \
    +custom_reward_function.reward_kwargs.audio_motion_clip_beats_ckpt_path="${AUDIO_MOTION_CLIP_BEATS_CKPT}" \
    +custom_reward_function.reward_kwargs.audio_motion_clip_embed_dim=768 \
    +custom_reward_function.reward_kwargs.min_tokens_required=18 \
    +custom_reward_function.reward_kwargs.base_reward=0.0 \
    +custom_reward_function.reward_kwargs.velocity_scale=0.05 \
    +custom_reward_function.reward_kwargs.similarity_weight=${SIMILARITY_WEIGHT} \
    +custom_reward_function.reward_kwargs.motion_quality_reward_ckpt_path="${MOTION_QUALITY_REWARD_CKPT_PATH}" \
    +custom_reward_function.reward_kwargs.motion_quality_weight=${MOTION_QUALITY_WEIGHT} \
    "$@"
