import os
import gymnasium as gym
import imageio
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

# Dossiers propres pour repartir sur une base saine
LOG_DIR = "./tensorboard_logs_200steps/"
MODEL_DIR = "./models_200steps/"
VIDEO_DIR = "./videos_200steps/"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

MAX_STEPS = 200
BUDGET_BASE = 500_000
BUDGET_LONG = 1_000_000


def entrainer_ppo(timesteps, nom_run):
    print(f"\n================ DÉMARRAGE {nom_run} ({timesteps} pas) ================")
    env = make_vec_env("Pusher-v5", n_envs=4, env_kwargs={"max_episode_steps": MAX_STEPS})
    eval_env = gym.make("Pusher-v5", max_episode_steps=MAX_STEPS)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{MODEL_DIR}/{nom_run}_best",
        log_path=f"{LOG_DIR}/{nom_run}_eval",
        eval_freq=5000,  # Note : 5000 * 4 envs = évalué tous les 20 000 pas réels
        deterministic=True,
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        tensorboard_log=LOG_DIR,
        verbose=1,
    )

    model.learn(total_timesteps=timesteps, tb_log_name=nom_run, callback=eval_callback)
    model.save(f"{MODEL_DIR}/{nom_run}_final")
    env.close()
    eval_env.close()


def entrainer_sac(timesteps, nom_run):
    print(f"\n================ DÉMARRAGE {nom_run} ({timesteps} pas) ================")
    env = gym.make("Pusher-v5", max_episode_steps=MAX_STEPS)
    eval_env = gym.make("Pusher-v5", max_episode_steps=MAX_STEPS)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{MODEL_DIR}/{nom_run}_best",
        log_path=f"{LOG_DIR}/{nom_run}_eval",
        eval_freq=10000,
        deterministic=True,
    )

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=300_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        ent_coef="auto",
        tensorboard_log=LOG_DIR,
        verbose=1,
    )

    model.learn(total_timesteps=timesteps, tb_log_name=nom_run, callback=eval_callback)
    model.save(f"{MODEL_DIR}/{nom_run}_final")
    env.close()
    eval_env.close()


def generer_video_unique(algo_class, model_path, output_name, nb_episodes=5):
    if not os.path.exists(model_path):
        print(f"Modèle introuvable : {model_path}")
        return

    print(f"Génération de la vidéo {output_name}.mp4...")
    model = algo_class.load(model_path)
    env = gym.make("Pusher-v5", render_mode="rgb_array", max_episode_steps=MAX_STEPS)
    frames = []

    for ep in range(nb_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        while not done:
            frames.append(env.render())
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        print(f"  [{output_name}] Épisode {ep + 1}/{nb_episodes} — Reward : {total_reward:.2f}")

    env.close()
    output_path = os.path.join(VIDEO_DIR, f"{output_name}.mp4")
    imageio.mimsave(output_path, frames, fps=30)
    print(f"-> Sauvegardé : {output_path}")


if __name__ == "__main__":
    # 1. PPO 500k
    entrainer_ppo(BUDGET_BASE, "PPO_500k")

    # 2. PPO 1M (2x plus long)
    entrainer_ppo(BUDGET_LONG, "PPO_1M")

    # 3. SAC 500k (placé en dernier car c'est le plus long en temps CPU)
    entrainer_sac(BUDGET_BASE, "SAC_500k")

    # 4. Génération des 3 vidéos comparatives (à partir du meilleur modèle sauvegardé)
    print("\n================ GÉNÉRATION DES VIDÉOS ================")
    generer_video_unique(PPO, f"{MODEL_DIR}/PPO_500k_best/best_model.zip", "1_PPO_500k_5ep")
    generer_video_unique(PPO, f"{MODEL_DIR}/PPO_1M_best/best_model.zip", "2_PPO_1M_5ep")
    generer_video_unique(SAC, f"{MODEL_DIR}/SAC_500k_best/best_model.zip", "3_SAC_500k_5ep")
    print("\nBenchmark complet terminé !")