import os
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim

os.system("")

ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]


# 1. THE 4-ROOM WORLD
class FourRoomsEnv:
    def __init__(self):
        self.GOALS = [(4, 4), (0, 0), (0, 4), (4, 0)]

    def reset(self, room_id, start_pos=None):
        self.room = room_id
        self.gx, self.gy = self.GOALS[room_id]
        if start_pos is None:
            while True:
                self.x = random.randint(0, 4)
                self.y = random.randint(0, 4)
                if (self.x, self.y) != (self.gx, self.gy):
                    break
        else:
            self.x, self.y = start_pos
        self.steps = 0
        return self._state()

    def _state(self):
        room_id_vec = [1.0 if i == self.room else 0.0 for i in range(4)]
        return [self.x / 4.0, self.y / 4.0] + room_id_vec

    def step(self, action):
        old_dist = abs(self.x - self.gx) + abs(self.y - self.gy)
        nx, ny = self.x, self.y

        if action == 0: ny = min(4, ny + 1)
        elif action == 1: ny = max(0, ny - 1)
        elif action == 2: nx = max(0, nx - 1)
        elif action == 3: nx = min(4, nx + 1)

        self.x, self.y = nx, ny
        self.steps += 1
        new_dist = abs(self.x - self.gx) + abs(self.y - self.gy)

        if (self.x, self.y) == (self.gx, self.gy):
            return self._state(), 5.0, True, False

        reward = 0.2 if new_dist < old_dist else -0.3
        timeout = self.steps >= 15
        return self._state(), reward, False, timeout


# 2. THE 4,868-PARAMETER BRAIN
def make_brain():
    return nn.Sequential(
        nn.Linear(6, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )


# 3. SURPRISE-AWARE HIPPOCAMPUS (Supports Selective Forgetting / Reconsolidation)
class ReconsolidatingHippocampus:
    def __init__(self, max_memories=48):
        self.max_memories = max_memories
        self.memories = []  # List of (state_list, q_snapshot)

    def reconsolidate(self, s_t, a_t, q_target, dist_thresh=0.05, surprise_thresh=0.40):
        """
        Compare live reality against stored memories at the same state.
        If reality strongly contradicts a memory, evict it automatically.
        No task labels or manual room-reset flags required.
        """
        if not self.memories:
            return 0

        mem_s = torch.tensor([m[0] for m in self.memories], dtype=torch.float32)  # [M, 6]
        mem_q = torch.stack([m[1] for m in self.memories])                       # [M, 4]

        # Distance between every stored memory and every state in the live batch
        dists = torch.cdist(mem_s, s_t)
        matches = (dists < dist_thresh).nonzero(as_tuple=False)

        to_prune = set()
        for mem_idx, batch_idx in matches.tolist():
            act = int(a_t[batch_idx].item())
            expected_q = mem_q[mem_idx, act].item()
            actual_q = q_target[batch_idx].item()
            if abs(expected_q - actual_q) > surprise_thresh:
                to_prune.add(mem_idx)

        if to_prune:
            self.memories = [m for i, m in enumerate(self.memories) if i not in to_prune]
        return len(to_prune)

    def store_room_summary(self, net, env, room_id, samples=12):
        net.eval()
        gx, gy = env.GOALS[room_id]
        all_squares = [(x, y) for x in range(5) for y in range(5) if (x, y) != (gx, gy)]
        chosen = random.sample(all_squares, samples)

        with torch.no_grad():
            for pos in chosen:
                state = env.reset(room_id, start_pos=pos)
                q_snapshot = net(torch.tensor(state, dtype=torch.float32)).detach().clone()

                # Update in place if this exact state is already stored
                updated = False
                for i, (ms, _) in enumerate(self.memories):
                    if sum((a - b) ** 2 for a, b in zip(ms, state)) < 1e-4:
                        self.memories[i] = (state, q_snapshot)
                        updated = True
                        break

                if not updated:
                    if len(self.memories) < self.max_memories:
                        self.memories.append((state, q_snapshot))
                    else:
                        idx = random.randint(0, self.max_memories - 1)
                        self.memories[idx] = (state, q_snapshot)

    def sample(self, batch_size=16):
        k = min(batch_size, len(self.memories))
        batch = random.sample(self.memories, k)
        states = torch.tensor([m[0] for m in batch], dtype=torch.float32)
        q_targets = torch.stack([m[1] for m in batch])
        return states, q_targets


# 4. EXAM
def evaluate(net, env, room_id):
    net.eval()
    gx, gy = env.GOALS[room_id]
    wins = 0
    with torch.no_grad():
        for x in range(5):
            for y in range(5):
                if (x, y) == (gx, gy):
                    continue
                state = env.reset(room_id, start_pos=(x, y))
                for _ in range(12):
                    q_vals = net(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())
                    state, _, reached_goal, _ = env.step(action)
                    if reached_goal:
                        wins += 1
                        break
    return (wins / 24.0) * 100.0


# 5. TRAINING + RECONSOLIDATION + SLEEP
def train_room_cl(net, target_net, optimizer, env, hippocampus, room_id, episodes=250):
    net.train()
    buffer = []
    total_steps = 0
    pruned_total = 0

    for ep in range(episodes):
        state = env.reset(room_id)
        eps = max(0.1, 1.0 - ep / 180.0)
        done = False

        while not done:
            if random.random() < eps:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    q_vals = net(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())

            next_state, reward, reached_goal, timeout = env.step(action)
            done = reached_goal or timeout

            buffer.append((state, action, reward, next_state, float(reached_goal)))
            if len(buffer) > 2000:
                buffer.pop(0)

            state = next_state
            total_steps += 1

            if len(buffer) >= 64 and total_steps % 2 == 0:
                batch = random.sample(buffer, 32)
                s, a, r, ns, g = zip(*batch)

                s_t = torch.tensor(s, dtype=torch.float32)
                a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
                r_t = torch.tensor(r, dtype=torch.float32)
                ns_t = torch.tensor(ns, dtype=torch.float32)
                g_t = torch.tensor(g, dtype=torch.float32)

                q_pred = net(s_t).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    q_next = target_net(ns_t).max(1).values
                    q_target = r_t + 0.9 * q_next * (1.0 - g_t)

                # RECONSOLIDATION: evict any stored memory contradicted by live reality
                pruned_total += hippocampus.reconsolidate(s_t, a_t, q_target)

                new_loss = nn.functional.mse_loss(q_pred, q_target)

                if len(hippocampus.memories) > 0:
                    mem_s, mem_q = hippocampus.sample(16)
                    replay_loss = nn.functional.mse_loss(net(mem_s), mem_q)
                    loss = new_loss + 2.0 * replay_loss
                else:
                    loss = new_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if total_steps % 50 == 0:
                target_net.load_state_dict(net.state_dict())

    target_net.load_state_dict(net.state_dict())
    return pruned_total


def sleep_consolidate(net, target_net, optimizer, hippocampus, cycles=80):
    if len(hippocampus.memories) == 0:
        return
    net.train()
    for _ in range(cycles):
        mem_s, mem_q = hippocampus.sample(24)
        loss = nn.functional.mse_loss(net(mem_s), mem_q)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    target_net.load_state_dict(net.state_dict())


# 6. LIVE ASCII VIEWER
def render_frame(env, step, last_move, visited, old_goal=None):
    header = f"Room {env.room} | Step {step:2d}/12 | Move: {last_move:<5} | Pos: ({env.x},{env.y})".ljust(54)
    lines = [header, "+---+---+---+---+---+"]
    for row_y in range(4, -1, -1):
        cells = []
        for col_x in range(5):
            if (col_x, row_y) == (env.x, env.y) and (col_x, row_y) == (env.gx, env.gy):
                cells.append(" W ")
            elif (col_x, row_y) == (env.x, env.y):
                cells.append(" A ")
            elif (col_x, row_y) == (env.gx, env.gy):
                cells.append(" T ")
            elif old_goal is not None and (col_x, row_y) == old_goal:
                cells.append(" X ")
            elif (col_x, row_y) in visited:
                cells.append(" * ")
            else:
                cells.append(" . ")
        lines.append("|" + "|".join(cells) + "|")
    lines.append("+---+---+---+---+---+")
    return "\n".join(lines)


def watch_agent(net, env, room_id, start_pos, old_goal=None, delay=0.35):
    net.eval()
    state = env.reset(room_id, start_pos=start_pos)
    visited = {(env.x, env.y)}
    won = False

    print(render_frame(env, 0, "START", visited, old_goal), flush=True)
    time.sleep(delay)

    with torch.no_grad():
        for step in range(1, 13):
            q_vals = net(torch.tensor(state, dtype=torch.float32))
            action = int(torch.argmax(q_vals).item())
            state, _, reached_goal, _ = env.step(action)
            visited.add((env.x, env.y))

            print("\033[8A" + render_frame(env, step, ACTION_NAMES[action], visited, old_goal), flush=True)
            time.sleep(delay)

            if reached_goal:
                won = True
                break

    if won:
        print(f"--> REACHED TREASURE in {step} steps!\n")
    else:
        print(f"--> FAILED / STUCK at ({env.x},{env.y}) (never reached {env.GOALS[room_id]})\n")


# ==============================================================================
# RUN THE FIX: WORLD SHIFT + CONTROL CHECK
# ==============================================================================
random.seed(42)
torch.manual_seed(42)

env = FourRoomsEnv()
brain = make_brain()
target = make_brain()
target.load_state_dict(brain.state_dict())
opt = optim.Adam(brain.parameters(), lr=1e-3)
hippo = ReconsolidatingHippocampus(max_memories=48)

print("=== PHASE 1: LEARN ALL 4 ROOMS SEQUENTIALLY ===")
for room in range(4):
    train_room_cl(brain, target, opt, env, hippo, room)
    hippo.store_room_summary(brain, env, room, samples=12)
    sleep_consolidate(brain, target, opt, hippo)

before_shift = [evaluate(brain, env, r) for r in range(4)]
print("Before Shift -> " + " | ".join(f"R{r}: {before_shift[r]:5.1f}%" for r in range(4)))
print(f"Stored memories: {len(hippo.memories)}/48\n")

# CONTROL TEST: Revisit UNCHANGED Room 1 (should prune ~0 memories!)
print("=== CONTROL CHECK: REVISIT UNCHANGED ROOM 1 ===")
pruned_ctrl = train_room_cl(brain, target, opt, env, hippo, room_id=1, episodes=80)
print(f"[Hippocampus] Pruned {pruned_ctrl} memories in unchanged Room 1 (want ~0)")
print(f"Remaining memories: {len(hippo.memories)}/48\n")

# WORLD SHIFT: Move Room 0's treasure from (4,4) -> (0,0)
print("=== PHASE 2: WORLD SHIFT (Room 0 moves (4,4) -> (0,0)) ===")
old_r0_goal = env.GOALS[0]
env.GOALS[0] = (0, 0)

pruned_shift = train_room_cl(brain, target, opt, env, hippo, room_id=0, episodes=250)
print(f"[Hippocampus] Auto-pruned {pruned_shift} stale memories on surprise!")
print(f"Slots remaining before saving new Room 0: {len(hippo.memories)}/48")

hippo.store_room_summary(brain, env, room_id=0, samples=12)
sleep_consolidate(brain, target, opt, hippo)

after_shift = [evaluate(brain, env, r) for r in range(4)]
print("After Shift  -> " + " | ".join(f"R{r}: {after_shift[r]:5.1f}%" for r in range(4)))
print(f"Post-Shift Avg: {sum(after_shift)/4:.1f}%  (Previously 86.5%, R0 was 45.8%)\n")

# LIVE ASCII VIEWER
input("Press Enter to watch the FIXED agent in PowerShell...")
print("\nLegend: [A]=Agent  [T]=Treasure  [X]=Old Ghost Treasure  [*]=Trail  [W]=Win\n")

print("1) Fixed Brain in SHIFTED Room 0 (starting near old ghost X at (3,3)):")
watch_agent(brain, env, room_id=0, start_pos=(3, 3), old_goal=old_r0_goal)

print("2) Fixed Brain in SHIFTED Room 0 (starting from center (2,2)):")
watch_agent(brain, env, room_id=0, start_pos=(2, 2), old_goal=old_r0_goal)

print("3) Fixed Brain in untouched Room 2 (treasure at (0,4)):")
watch_agent(brain, env, room_id=2, start_pos=(4, 0))