import os
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

class NextBestViewCustomCallback(BaseCallback):
    def __init__(
        self,
        output_file,
        verify_env,
        test_env,
        check_freq=10000,
        step_size=10,
        best_model_path=None,
        save_freq=None,
        save_path=None,
        verbose: int = 1,
    ):
        super(NextBestViewCustomCallback, self).__init__(verbose)
        self.output_file = output_file
        self.verify_env = verify_env
        self.test_env = test_env
        self.step_size = (
            step_size
            if step_size is not None
            else getattr(self.verify_env or self.test_env, 'max_step', 30)
        )
        self.check_freq = check_freq
        self.cnt = 0
        self.best_coverage = -np.inf
        self.best_model_path = best_model_path
        self.save_freq = save_freq
        self.save_path = save_path or "."
        self._last_save_step = 0
        self._last_eval_step = 0

    def _init_callback(self) -> None:
        if self.save_path:
            os.makedirs(self.save_path, exist_ok=True)
        if self.output_file:
            try:
                os.makedirs(os.path.dirname(self.output_file) or ".", exist_ok=True)
            except Exception:
                pass

    def _on_rollout_end(self) -> None:
        pass

    def _on_step(self) -> bool:
        eval_due_to_checkpoint = False
        current_step = self.num_timesteps if self.num_timesteps > 0 else self.n_calls

        # 1. Periodic Checkpoint
        if self.save_freq and (current_step - self._last_save_step) >= self.save_freq:
            self._last_save_step = current_step
            path = os.path.join(
                self.save_path, f"rl_nbv_periodic_{self.num_timesteps}_steps"
            )
            self.model.save(path)
            eval_due_to_checkpoint = True
            if self.verbose >= 1:
                print(
                    f"[Checkpoint] Periodic save at step {self.num_timesteps} to {path}"
                )

        # 2. Evaluation & Best Model Checkpoint
        eval_due_to_check_freq = bool(
            self.check_freq and (current_step - self._last_eval_step) >= self.check_freq
        )

        if eval_due_to_checkpoint or eval_due_to_check_freq:
            self._last_eval_step = current_step
            with open(self.output_file, "a+", encoding="utf-8") as f:
                f.write("------ {} ------\n".format(self.cnt))
            self.cnt += 1
            cur_coverage = self._caculate_average_coverage()
            if cur_coverage > self.best_coverage:
                self.best_coverage = cur_coverage
                if self.best_model_path:
                    if self.verbose >= 1:
                        print(
                            f"[Best Model] New best coverage: {self.best_coverage:.22f}%! Saving to {self.best_model_path}"
                        )
                    self.model.save(self.best_model_path)
        return True

    def _caculate_average_coverage(self):
        eval_env = self.verify_env if self.verify_env is not None else self.test_env
        model_size = eval_env.shapenet_reader.model_num
        average_coverage = np.zeros(self.step_size)
        
        # In a generic test env, it may be wrapped. Use its underlying attribute if present, or assume a default.
        if hasattr(eval_env, 'terminated_coverage'):
            target_coverage = float(eval_env.terminated_coverage)
        else:
            target_coverage = 0.97
            
        reached_view_counts = []
        for model_id in range(model_size):
            obs, _ = eval_env.reset()
            coverages = np.zeros(self.step_size)
            
            # eval_env.current_coverage might not be directly accessible if it's a VecEnv
            if hasattr(eval_env, 'current_coverage'):
                coverages[0] = eval_env.current_coverage
            else:
                coverages[0] = 0.0 # Will be updated in step
                
            average_coverage[0] += coverages[0]
            n_envs = getattr(eval_env, "num_envs", 1)
            lstm_states = None
            episode_starts = np.ones((n_envs,), dtype=bool)
            for step_id in range(self.step_size - 1):
                action, lstm_states = self.model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True,
                )
                obs, rewards, terminated, truncated, info = eval_env.step(action)
                
                # Check if it's a VecEnv info (list of dicts) or a single env info (dict)
                if isinstance(info, list) or isinstance(info, tuple):
                    current_cov = info[0].get("current_coverage", 0.0)
                    term_arr = np.asarray(terminated, dtype=bool).reshape(-1)
                    trunc_arr = np.asarray(truncated, dtype=bool).reshape(-1)
                    done_arr = np.logical_or(term_arr, trunc_arr)
                    is_done = bool(done_arr[0])
                    episode_starts = done_arr
                else:
                    current_cov = info.get("current_coverage", 0.0)
                    is_done = bool(terminated) or bool(truncated)
                    episode_starts = np.full((n_envs,), is_done, dtype=bool)
                    
                coverages[step_id + 1] = current_cov
                average_coverage[step_id + 1] += coverages[step_id + 1]

                if is_done:
                    for rem_step in range(step_id + 2, self.step_size):
                        coverages[rem_step] = current_cov
                        average_coverage[rem_step] += current_cov
                    break

            reached_indices = np.where(coverages >= target_coverage)[0]
            if reached_indices.size > 0:
                reached_view_counts.append(int(reached_indices[0] + 1))

        average_coverage = average_coverage / model_size
        average_coverage = average_coverage * 100

        avg_optimal_views = None
        if reached_view_counts:
            avg_optimal_views = float(np.mean(reached_view_counts))

        with open(self.output_file, "a+", encoding="utf-8") as f:
            f.write("average_coverage: ")
            for i in range(self.step_size):
                f.write("[{}]:{:.2f} ".format(i + 1, average_coverage[i]))
            f.write("\n")
            if avg_optimal_views is not None:
                f.write(
                    "optimal_view_count(target={:.2f}%): {:.2f} (reached_models={}/{})\n".format(
                        target_coverage * 100,
                        avg_optimal_views,
                        len(reached_view_counts),
                        model_size,
                    )
                )
            else:
                f.write(
                    "optimal_view_count(target={:.2f}%): not_reached (reached_models=0/{})\n".format(
                        target_coverage * 100,
                        model_size,
                    )
                )

        if self.verbose >= 1:
            print(
                "[Eval] average_coverage: "
                + " ".join(
                    "[{}]:{:.2f}".format(i + 1, average_coverage[i])
                    for i in range(self.step_size)
                )
            )
            if avg_optimal_views is not None:
                print(
                    "[Eval] optimal_view_count(target={:.2f}%): {:.2f} (reached_models={}/{})".format(
                        target_coverage * 100,
                        avg_optimal_views,
                        len(reached_view_counts),
                        model_size,
                    )
                )
            else:
                print(
                    "[Eval] optimal_view_count(target={:.2f}%): not_reached (reached_models=0/{})".format(
                        target_coverage * 100,
                        model_size,
                    )
                )

        return average_coverage[self.step_size - 1]
