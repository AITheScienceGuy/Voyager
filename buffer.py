#!/usr/bin/env python

import numpy as np
import torch
from collections import deque

class ReplayBuffer:
    def __init__(self, capacity=10000, num_envs=8, seq_len=50):
        self.capacity = capacity
        self.num_envs = num_envs
        self.seq_len = seq_len
        self.pos = 0
        self.full = False
        
        self.obs = np.zeros((capacity, num_envs, 4, 64, 64), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, num_envs, 4, 64, 64), dtype=np.uint8)
        self.actions = np.zeros((capacity, num_envs), dtype=np.int64)
        self.rewards = np.zeros((capacity, num_envs), dtype=np.float32)
        self.dones = np.zeros((capacity, num_envs), dtype=np.float32)
        self.terminals = np.zeros((capacity, num_envs), dtype=np.float32)

        self.term_indices = deque()
        self.rew_indices = deque()

        self.priorities_wm = np.ones((capacity, num_envs), dtype=np.float32)
        self.priorities_rl = np.ones((capacity, num_envs), dtype=np.float32)
        self.max_priority_wm = 1.0
        self.max_priority_rl = 1.0
        self.pser_eps = 1e-6

    def add_batch(self, obs_batch, next_obs_batch, act_batch, rew_batch, done_batch, term_batch, rew_eps=0.01):
        if obs_batch.dtype != np.uint8:
            obs_batch = (obs_batch * 255).astype(np.uint8)
        if next_obs_batch.dtype != np.uint8:
            next_obs_batch = (next_obs_batch * 255).astype(np.uint8)
            
        if self.full:
            while len(self.term_indices) > 0 and self.term_indices[0][0] == self.pos:
                self.term_indices.popleft()
            while len(self.rew_indices) > 0 and self.rew_indices[0][0] == self.pos:
                self.rew_indices.popleft()

        self.obs[self.pos] = obs_batch
        self.next_obs[self.pos] = next_obs_batch
        self.actions[self.pos] = act_batch
        self.rewards[self.pos] = rew_batch
        self.dones[self.pos] = done_batch
        self.terminals[self.pos] = term_batch
        
        term_envs = np.where(term_batch > 0.5)[0]
        for env_idx in term_envs:
            self.term_indices.append((self.pos, env_idx))
            
        rew_envs = np.where(np.abs(rew_batch) > rew_eps)[0]
        for env_idx in rew_envs:
            self.rew_indices.append((self.pos, env_idx))

        self.priorities_wm[self.pos, :] = self.max_priority_wm
        self.priorities_rl[self.pos, :] = self.max_priority_rl

        self.pos += 1
        if self.pos >= self.capacity:
            self.full = True
            self.pos = 0

    def _valid_starts(self, curr_size, recent_only_pct=1.0):
        if not self.full:
            max_start = self.pos - self.seq_len
            if max_start < 0:
                return np.array([], dtype=np.int64)
            starts = np.arange(0, max_start + 1, dtype=np.int64)
            if recent_only_pct < 1.0:
                start_bound = int(curr_size * (1.0 - recent_only_pct))
                starts = starts[starts >= start_bound]
            return starts

        starts = np.arange(0, self.capacity, dtype=np.int64)
        delta = (self.pos - starts) % self.capacity
        valid = delta >= self.seq_len
        starts = starts[valid]

        if recent_only_pct < 1.0:
            age = (self.pos - starts) % self.capacity
            max_age = int(self.capacity * recent_only_pct)
            starts = starts[age <= max_age]

        return starts

    def sample_sequence_pser(self, batch_size, recent_only_pct=1.0, 
                             alpha=0.6, beta=0.4, uniform_mix=0.1, priority_kind="wm"):
        curr_size = self.capacity if self.full else self.pos
        if curr_size < self.seq_len: return None
        starts = self._valid_starts(curr_size, recent_only_pct=recent_only_pct)
        if len(starts) == 0: return None

        target_priorities = self.priorities_wm if priority_kind == "wm" else self.priorities_rl
        sub_priorities = target_priorities[starts, :]
        sub_priorities = np.maximum(sub_priorities, self.pser_eps)
        probs = sub_priorities ** alpha
        
        flat_probs = probs.ravel()
        total_p = flat_probs.sum()
        flat_probs = np.ones_like(flat_probs) / flat_probs.size if total_p <= 0 else flat_probs / total_p

        if uniform_mix > 0.0:
            uniform_p = 1.0 / flat_probs.size
            flat_probs = (1.0 - uniform_mix) * flat_probs + uniform_mix * uniform_p
            flat_probs /= flat_probs.sum()

        flat_indices = np.random.choice(flat_probs.size, size=batch_size, replace=True, p=flat_probs)
        chosen_probs = flat_probs[flat_indices]

        row_indices = flat_indices // self.num_envs
        chosen_envs = flat_indices % self.num_envs
        chosen_starts = starts[row_indices]

        N = flat_probs.size
        w = (N * chosen_probs) ** (-beta)
        w = w / (w.max() + 1e-8)

        if self.full:
            seq_idxs = (chosen_starts[:, None] + np.arange(self.seq_len)) % self.capacity
        else:
            seq_idxs = chosen_starts[:, None] + np.arange(self.seq_len)

        envs_exp = chosen_envs[:, None]

        batch_obs      = self.obs[seq_idxs, envs_exp]
        batch_next_obs = self.next_obs[seq_idxs, envs_exp]
        batch_act      = self.actions[seq_idxs, envs_exp]
        batch_rew      = self.rewards[seq_idxs, envs_exp]
        batch_boundary = self.dones[seq_idxs, envs_exp]
        batch_terminal = self.terminals[seq_idxs, envs_exp]

        return (
            torch.from_numpy(batch_obs).float().div_(255.0),
            torch.from_numpy(batch_next_obs).float().div_(255.0),
            torch.from_numpy(batch_act).long(),
            torch.from_numpy(batch_rew).float().unsqueeze(2),
            torch.from_numpy(batch_boundary).float().unsqueeze(2),
            torch.from_numpy(batch_terminal).float().unsqueeze(2),
            torch.tensor(w, dtype=torch.float32).unsqueeze(1),
            chosen_starts,
            chosen_envs
        )

    def update_priorities(self, starts, envs, new_priorities, kind="wm"):
        new_priorities = np.asarray(new_priorities, dtype=np.float32)
        new_priorities = np.maximum(new_priorities, self.pser_eps)

        starts = np.asarray(starts, dtype=np.int64)
        envs = np.asarray(envs, dtype=np.int64)

        if kind == "wm":
            np.maximum.at(self.priorities_wm, (starts, envs), new_priorities)
            batch_max = new_priorities.max() if new_priorities.size > 0 else 0.0
            self.max_priority_wm = max(self.max_priority_wm, float(batch_max))
        else:
            np.maximum.at(self.priorities_rl, (starts, envs), new_priorities)
            batch_max = new_priorities.max() if new_priorities.size > 0 else 0.0
            self.max_priority_rl = max(self.max_priority_rl, float(batch_max))

    def sample_dynamic_event_windows(self, batch_size, max_window_len=128):
        """
        Dynamically extracts exact trajectory windows between rewards/terminations,
        applying optimal length bucketing for GPU batching.
        """
        if len(self.term_indices) == 0 and len(self.rew_indices) == 0:
            return None

        all_anchors = list(self.term_indices) + list(self.rew_indices)
        B = batch_size
        
        obs_list, next_obs_list, act_list, rew_list, bound_list, term_list = [], [], [], [], [], []
        
        max_tries = 5 * B
        tries = 0
        valid_windows = 0
        
        while valid_windows < B and tries < max_tries:
            tries += 1
            pos, env = all_anchors[np.random.randint(len(all_anchors))]
            
            start_scan = pos - max_window_len + 1
            if not self.full and start_scan < 0:
                start_scan = 0
                
            if self.full:
                scan_window = (np.arange(start_scan, pos + 1) % self.capacity).astype(np.int64)
            else:
                scan_window = np.arange(start_scan, pos + 1, dtype=np.int64)
                
            if len(scan_window) == 0:
                continue

            past_window = scan_window[:-1]
            if len(past_window) > 0:
                past_rews = np.abs(self.rewards[past_window, env]) > 0.01
                past_dones = self.dones[past_window, env] > 0.5
                anchors_in_scan = past_rews | past_dones
                
                if np.any(anchors_in_scan):
                    relative_idx = np.where(anchors_in_scan)[0][-1]
                    window = scan_window[relative_idx + 1:]
                else:
                    window = scan_window
            else:
                window = scan_window
                
            if len(window) < 2: 
                continue
                
            if self.dones[window[:-1], env].sum() > 0:
                continue
                
            obs_list.append(self.obs[window, env])
            next_obs_list.append(self.next_obs[window, env])
            act_list.append(self.actions[window, env])
            rew_list.append(self.rewards[window, env])
            bound_list.append(self.dones[window, env])
            term_list.append(self.terminals[window, env])
            valid_windows += 1

        if valid_windows == 0:
            return None
            
        # Length Bucketing to avoid O(T^3) explosion from a single outlier
        actual_max = max([len(w) for w in act_list])
        buckets = [16, 32, 64, 128, 256, 512]
        batch_max_len = next((b for b in buckets if b >= actual_max), actual_max)
        
        def pad_array(arr, target_len):
            shape = list(arr.shape)
            shape[0] = target_len - arr.shape[0]
            padding = np.zeros(shape, dtype=arr.dtype)
            return np.concatenate([arr, padding], axis=0)

        padded_obs, padded_next_obs, padded_act, padded_rew, padded_bound, padded_term, masks = [], [], [], [], [], [], []
        
        for i in range(valid_windows):
            L = len(act_list[i])
            mask = np.zeros(batch_max_len, dtype=np.float32)
            mask[:L] = 1.0 
            masks.append(mask)
            
            padded_obs.append(pad_array(obs_list[i], batch_max_len))
            padded_next_obs.append(pad_array(next_obs_list[i], batch_max_len))
            padded_act.append(pad_array(act_list[i], batch_max_len))
            padded_rew.append(pad_array(rew_list[i], batch_max_len))
            padded_bound.append(pad_array(bound_list[i], batch_max_len))
            padded_term.append(pad_array(term_list[i], batch_max_len))

        return (
            torch.from_numpy(np.stack(padded_obs)).float().div_(255.0),
            torch.from_numpy(np.stack(padded_next_obs)).float().div_(255.0),
            torch.from_numpy(np.stack(padded_act)).long(),
            torch.from_numpy(np.stack(padded_rew)).float().unsqueeze(-1),
            torch.from_numpy(np.stack(padded_bound)).float().unsqueeze(-1),
            torch.from_numpy(np.stack(padded_term)).float().unsqueeze(-1),
            torch.from_numpy(np.stack(masks)).float() 
        )

    def __len__(self):
        return (self.capacity if self.full else self.pos) * self.num_envs
