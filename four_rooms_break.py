import os
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim

# Enable clean in-place animation in Windows PowerShell / Terminal
os.system("")

ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]


# 1. THE 4-ROOM WORLD (Now supports moving treasures mid-run)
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

        if action == 0: ny = min(4, ny + 1)    # Up
        elif action == 1: ny = max(0, ny - 1)  # Down
        elif action == 2: nx = max(0, nx - 1)  # Left
        elif action == 3: nx = min(4, nx + 1)  # Right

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


# 3. THE NAIVE HIPPOCAMPUS (No conflict detection, random overwrite when full)
class Hippocampus:
    def __init__(self, max_memories=48):
        self.max_memories = max_memories
        self.memories = []

    def store_room_summary(self, net, env, room_id, samples=12):
        net.eval()
        gx, gy = env.GOALS[room_id]
        all_squares = [(x, y) for x in range(5) for y in range(5) if (x, y) != (gx, gy)]
        chosen = random.sample(all_squares, samples)

        with torch.no_grad():
            for pos in chosen:
                state = env.reset(room_id, start_pos=pos)
                q_snapshot = net(torch.tensor(state, dtype=torch.float32)).detach().clone()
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


# 5. TRAINING + SLEEP
def train_room_cl(net, target_net, optimizer, env, hippocampus, room_id, episodes=250):
    net.train()
    buffer = []
    total_steps = 0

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

            # Move cursor up 8 lines to animate cleanly in place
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
# BREAK TEST 1: STARVED MEMORY (Only 2 snapshots per room = 8 total)
# ==============================================================================
print("=== BREAK TEST 1: STARVED MEMORY (8 snapshots total, 2 per room) ===")
random.seed(42)
torch.manual_seed(42)

env1 = FourRoomsEnv()
brain1 = make_brain()
target1 = make_brain()
target1.load_state_dict(brain1.state_dict())
opt1 = optim.Adam(brain1.parameters(), lr=1e-3)
hippo1 = Hippocampus(max_memories=8)

scores1 = []
for room in range(4):
    train_room_cl(brain1, target1, opt1, env1, hippo1, room)
    hippo1.store_room_summary(brain1, env1, room, samples=2)
    sleep_consolidate(brain1, target1, opt1, hippo1)
    row = [evaluate(brain1, env1, r) for r in range(4)]
    scores1.append(row)
    print(f"After Room {room} -> " + " | ".join(f"R{r}: {row[r]:5.1f}%" for r in range(4)))

bwt1 = sum(scores1[3][i] - scores1[i][i] for i in range(3)) / 3.0
print(f"Starved Memory Avg: {sum(scores1[3])/4:.1f}% | BWT: {bwt1:+.1f}%\n")


# ==============================================================================
# BREAK TEST 2: STALE-MEMORY SABOTAGE (Room 0's treasure moves!)
# ==============================================================================
print("=== BREAK TEST 2: WORLD SHIFT (Room 0 treasure moves (4,4) -> (0,0)) ===")
random.seed(42)
torch.manual_seed(42)

env2 = FourRoomsEnv()
brain2 = make_brain()
target2 = make_brain()
target2.load_state_dict(brain2.state_dict())
opt2 = optim.Adam(brain2.parameters(), lr=1e-3)
hippo2 = Hippocampus(max_memories=48)

for room in range(4):
    train_room_cl(brain2, target2, opt2, env2, hippo2, room)
    hippo2.store_room_summary(brain2, env2, room, samples=12)
    sleep_consolidate(brain2, target2, opt2, hippo2)

before_shift = [evaluate(brain2, env2, r) for r in range(4)]
print("Before Shift -> " + " | ".join(f"R{r}: {before_shift[r]:5.1f}%" for r in range(4)))

# THE TWIST: Room 0's treasure suddenly relocates to the opposite corner!
old_r0_goal = env2.GOALS[0]
env2.GOALS[0] = (0, 0)
print(f"\n[!] Room 0 treasure moved from {old_r0_goal} to {env2.GOALS[0]}! Retraining Room 0...")

train_room_cl(brain2, target2, opt2, env2, hippo2, room_id=0)
hippo2.store_room_summary(brain2, env2, room_id=0, samples=12)
sleep_consolidate(brain2, target2, opt2, hippo2)

after_shift = [evaluate(brain2, env2, r) for r in range(4)]
print("After Shift  -> " + " | ".join(f"R{r}: {after_shift[r]:5.1f}%" for r in range(4)))
print(f"Post-Shift Avg: {sum(after_shift)/4:.1f}%\n")


# ==============================================================================
# LIVE ASCII VIEWER
# ==============================================================================
input("Press Enter to watch your agent live in PowerShell...")
print("\nLegend: [A]=Agent  [T]=Treasure  [X]=Old Ghost Treasure  [*]=Trail  [W]=Win\n")

print("1) Watching Brain #2 in SHIFTED Room 0 (starting near old ghost treasure X):")
watch_agent(brain2, env2, room_id=0, start_pos=(3, 3), old_goal=old_r0_goal)

print("2) Watching Brain #2 in SHIFTED Room 0 (starting from center (2,2)):")
watch_agent(brain2, env2, room_id=0, start_pos=(2, 2), old_goal=old_r0_goal)

print("3) Checking Brain #2 in untouched Room 2 (treasure at top-left (0,4)):")
watch_agent(brain2, env2, room_id=2, start_pos=(4, 0))