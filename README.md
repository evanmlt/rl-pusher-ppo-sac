# Reinforcement learning on a robotic pusher (PPO vs SAC)

[English](#english) | [Français](#français)

![PPO 500k, PPO 1M and SAC 500k after training](media/comparison.gif)

## English

Mini-project, December 2026 (5th year of engineering school, MEA).

Comparison of two deep reinforcement learning algorithms, PPO and SAC, on the MuJoCo `Pusher-v5` task from Gymnasium: a 7-DOF arm has to push an object to a target position on a table.

### Setup

| Run | Algorithm | Steps | Episodes | Main settings |
|---|---|---|---|---|
| PPO 500k | PPO (on-policy) | 500,000 | 2,500 | 4 parallel envs, lr 3e-4, batch 64, clip 0.2 |
| PPO 1M | PPO (on-policy) | 1,000,000 | 5,000 | same as above |
| SAC 500k | SAC (off-policy) | 500,000 | 2,500 | buffer 300k, batch 256, automatic entropy coefficient |

Episodes are limited to 200 steps. The best model of each run is selected by periodic evaluation (`EvalCallback`) and used to record 5 episodes.

### Results

| Run | Final mean reward | CPU training time |
|---|---|---|
| PPO 500k | -52 | about 5 min |
| PPO 1M | -41 | about 14 min |
| SAC 500k | -40 | more than 2 h |

- SAC reaches the best reward with half the interactions of PPO 1M: it is much more sample-efficient, thanks to the replay buffer and entropy maximisation.
- PPO is far cheaper to compute and very stable, but needs more interactions to reach the same level.
- In practice, PPO is the better choice when simulation is cheap, SAC when interactions are expensive (for example on a real robot).

Videos of each policy are in [media/](media/) and the slides (in French) in [docs/presentation.pptx](docs/presentation.pptx).

### Running it

```
pip install -r requirements.txt
python train_pusher.py
```

The script trains the three runs one after the other, logs to TensorBoard and saves the models and videos in local folders.

Tools: Python, Gymnasium, MuJoCo, Stable-Baselines3.

---

## Français

Mini-projet, décembre 2026 (5e année d'école d'ingénieur, MEA).

Comparaison de deux algorithmes d'apprentissage par renforcement profond, PPO et SAC, sur la tâche MuJoCo `Pusher-v5` de Gymnasium : un bras 7 axes doit pousser un objet jusqu'à une position cible sur une table.

### Entraînement

| Essai | Algorithme | Pas | Épisodes | Paramètres principaux |
|---|---|---|---|---|
| PPO 500k | PPO (on-policy) | 500 000 | 2 500 | 4 environnements parallèles, lr 3e-4, batch 64, clipping 0,2 |
| PPO 1M | PPO (on-policy) | 1 000 000 | 5 000 | idem |
| SAC 500k | SAC (off-policy) | 500 000 | 2 500 | buffer 300k, batch 256, coefficient d'entropie automatique |

Les épisodes sont limités à 200 pas. Le meilleur modèle de chaque essai est retenu par évaluation périodique (`EvalCallback`) et sert à enregistrer 5 épisodes.

### Résultats

| Essai | Récompense moyenne finale | Temps CPU |
|---|---|---|
| PPO 500k | -52 | environ 5 min |
| PPO 1M | -41 | environ 14 min |
| SAC 500k | -40 | plus de 2 h |

- SAC atteint la meilleure récompense avec deux fois moins d'interactions que PPO 1M : il est beaucoup plus efficace en nombre d'échantillons, grâce au replay buffer et à la maximisation de l'entropie.
- PPO est bien moins coûteux en calcul et très stable, mais il lui faut plus d'interactions pour atteindre le même niveau.
- PPO est donc préférable quand la simulation est peu coûteuse, SAC quand chaque interaction coûte cher (sur un robot réel par exemple).

Les vidéos sont dans [media/](media/) et la présentation dans [docs/presentation.pptx](docs/presentation.pptx).

Outils : Python, Gymnasium, MuJoCo, Stable-Baselines3.
