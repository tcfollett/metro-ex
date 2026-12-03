import numpy as np
import time

rng = np.random.default_rng(10)

d = 3
N = 1000
delta = 0.5                 
a_len = 4.0                 
n_flip = 10                 

a = np.zeros(d)             
a[0] = a_len
a[1] = a_len               

start = a.copy()            

def prob(x):                
    return np.exp(-np.sum((x - a)**2)) + np.exp(-np.sum((x + a)**2))

def metro(n_steps, delta, x_start):

    x_cur = x_start
    sequence = []
    n_accepted = 0

    for _ in range(n_steps):
        rand_r = rng.uniform(0, 1, d)
        x_next = x_cur + (2*rand_r-1)*delta

        prob_cur = prob(x_cur)          
        prob_next = prob(x_next)        
        ratio = prob_next / prob_cur

        accepted = False                
        if ratio > 1:
            x_cur = x_next
            n_accepted += 1
            accepted = True            
        else:
            rand_z = rng.uniform(0, 1)
            if ratio > rand_z:
                x_cur = x_next
                n_accepted += 1
                accepted = True        

        if accepted and n_flip and n_accepted % n_flip == 0:
            x_cur = x_cur.copy()
            x_cur[0] = -x_cur[0]
            x_cur[1] = -x_cur[1]

        sequence.append(x_cur)

    return np.array(sequence), n_accepted / n_steps


t0 = time.perf_counter()
# batches

n_batches = 10
batch_estimates = []
for b in range(n_batches):
    rng = np.random.default_rng(10 + b)
    seq_b, acc_b = metro(N, delta, start)
    batch_estimates.append((seq_b**2).mean())
batch_estimates = np.array(batch_estimates)
batch_mean = batch_estimates.mean()
batch_error = batch_estimates.std() / np.sqrt(n_batches)

print(f"batches                : {n_batches}")
print(f"<x^2> batch average    : {batch_mean}")
print(f"batch error            : {batch_error}")                       

print(f"time: {time.perf_counter() - t0:.1f} s")