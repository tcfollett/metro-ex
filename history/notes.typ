#set text(font: "New Computer Modern")
#import "@preview/physica:0.9.8": *

= Problem 8/31/26
\
== Graph 9/1/26
#figure(
  image("images/running_avg.png", width: 80%),
  caption: [The running average.],
) <fig1>

The blue line is the running average and the black is the limit $pi/4$. As $N$ gets larger, the running average approaches the limit.
\

== Notes from Dr. Holland 9/2/26
$
  w_i space i = 1,...,N
$
$
  overline(w) = 1/N sum ^N _(i=1) w_i
$
$
  overline(w^2) = 1/N sum ^N _(i=1) w^2_i
$
$
  sigma_w^2 = overline(w^2) - (overline(w))^2
$
$
  overline(w) plus.minus 1/sqrt(N) (sigma_w)
$

== 9/7/26
Working backwards from $pi/4$.

Random numbers between 0 and 1.

Pairing $(r_1,r_2), (r_3,r_4),... (r_n, r_(n+1))$

#table(
  columns: 2,
  [*$x$*], [*$y$*],
  [$r_1$], [$r_2$],
  [$r_3$], [$r_4$],
  [$...$], [$...$],
  [$r_n$], [$r_(n+1)$],
)
$
  z^2 = x^2 + y^2
$
If 
$
  z^2 < 1 arrow 1 \
  z^2 > 1 arrow 0
$
$"avg" 1/N (1+0+1+1+0+1+...) space N arrow infinity, "avg" arrow pi/4$

0 does NOT add to the avg!!

- make a chart of values less than one (blue) and values greater than one (black)

#figure(
  image("images/io_points.png", width: 80%),
  caption: [points of $z^2$, $N = 10000$],
) <fig2>

The blue dots create a (quarter) circle. $x^2 + y^2$ checks if they inside the radius 1 of the circle. 

So the average is $pi/4$ because the amount of points "inside" the radius is a fourth of a circle?? (remember "uniformly distributed") We are only taking the average of the inside points.

As $N arrow infinity$ the points inside radius one = the area of the quarter circle and the total points = the area of the square.

#figure(
  image("images/io_points2.png", width: 80%),
  caption: [points of $z^2$, $N = 10000000$],
) <fig3>
\
For random values between -1 and 1

#figure(
  image("images/circle.png", width: 80%),
  caption: [points of $z^2$, $N = 10000000$],
) <fig3>

= Problem 9/9/2026
$r_n in [0,1]$.

Pairing $(r_1,r_2,r_3),... (r_n, r_(n+1),r_(n+2))$

#table(
  columns: 3,
  [*$x$*], [*$y$*], [*$z$*],
  [$r_1$], [$r_2$], [$r_3$],
  [$r_4$], [$r_5$], [$r_6$],
  [$...$], [$...$], [$...$],
  [$r_n$], [$r_(n+1)$], [$r_(n+2)$],
)
$
  (r_n)^2 + (r_(n+1))^2 + (r_(n+2))^2 < 1
$
$
  z=(r_n)^2 + (r_(n+1))^2 + (r_(n+2))^2
$
If 
$
  "yes" arrow 1 \
  "no" arrow 0
$
$"avg" 1/N (1+0+1+1+0+1+...) space N arrow infinity, "avg" arrow ?$

== Theory before experiment 9/9/26
A unit cube with binary values 1 inside a unit 1/8 sphere.

as $N arrow infinity$ for uniformly distributed points the amount of $z < 1$ is the volume of the unit 1/8 sphere $V_s$
$
  z<1 arrow V_s arrow 1/8 4/3 pi r^3 = 1/6 pi r^3
$
($"radius"=1$ because values [0,1])

So
$
  z<1 arrow pi/6 space "as" N arrow infinity
$
The total amount of points N becomes the volume of the unit cube $V_c = 1^3$
$
  "as" N arrow infinity, space N=V_c
$
So back to $"avg" 1/N (1+0+1+1+0+1+...) space N arrow infinity, "avg" arrow ?$ the average as $N arrow infinity$ is the 
$
  "avg" = frac(V_s,N) = frac(V_s,V_c) = pi/6
$

== For any $n$-tuple of numbers
The volume a $d$-dimensional ball is
$
  V_d (r) = frac(pi^(d/2),Gamma(d/2 +1))
$
The volume a $d$-dimensional box is
$
  V_d = product_(i=1)^d s_i
$
So for $r_n in [0,1]$ as $N arrow infinity$ for an dimension $d$
$
  "avg" = frac(pi^(d/2),Gamma(d/2 +1)) / (product_(i=1)^d s_i) = frac(pi^(d/2),Gamma(d/2 +1))
$

== Prediction
3 dim: $pi/6 approx 0.523598775598$

4 dim: $frac(pi^2,2) approx 4.93480220054$

5 dim: $frac(8pi^2,15) approx 5.26378901391$

4 dim and 5 dim not right. probability can be at max 1. also as dim increase the volume should theoretically decrease

== 9/11/26
need the positive unit box for the avg
$
    "avg"  = frac(pi^(d/2),Gamma(d/2 +1)) "divided by volume of the positive unit box"
$
for 2 dim: $1/4$
for 3 dim: $1/8$

how does the number of axes change when you go up a dimension. only one section can be a positive unit box.

the number of axes equals the number of dimensions
=== new code for any n dimensions
```python
import time
import numpy as np
import matplotlib.pyplot as plt

start_time = time.perf_counter()

RAND_N = 10000
SIM_N = 100
n = 3

rng = np.random.default_rng()

avg_list = []

for _ in range(SIM_N):
    num_list = rng.uniform(0.0, 1.0, RAND_N)

    square_list = [
        sum(x**2 for x in num_list[i:i+n])
        for i in range(0, len(num_list), n)
    ]

    bin_list = (np.array(square_list) < 1.0).astype(int)

    current_avg = bin_list.mean()

    avg_list.append(current_avg)

avg_list = np.array(avg_list)
final_avg = avg_list.mean()
final_std_dev = avg_list.std()

print(f"Final Average of Averages: {final_avg}")
print(f"Standard Deviation:        {final_std_dev}")

end_time = time.perf_counter()
print(f"Runtime: {end_time - start_time:.4f} seconds")
```
---

Got it! 

for any n dimensions an axis can be positive or negative

if there are n possibilities then there are $2^n$ combinations and one of these results in a positive unit box

example: for 3 dimensions the number of octants is
$
  2^3 = 8
$
so for any number n axes the total "sections" are $2^n$

to get the correct hypersphere volume for a "section", it must be divided by $2^n$

so the avg as $N arrow infinity$ is
$
  frac(pi^(d/2),Gamma(d/2 +1)) 1/2^d
$
=== Recalculated predictions
3 dim: $pi/6 approx 0.523598775598$

4 dim: $frac(pi^2,32) approx 0.3084251375$

5 dim: $frac(8pi^2,480) approx 0.1644934067$

should try to get a graph of the avgs; assuming that they approach 0

=== code results
For 100 simulations with 10000 random numbers each

- 3 dimensions:
```
Final Average of Averages: 0.5231343731253749
Standard Deviation: 0.008526704768791199
Runtime: 0.2633 seconds
```
- 4 dimensions:
```
Final Average of Averages: 0.308736
Standard Deviation: 0.008826273505846057
Runtime: 0.2807 seconds
```
- 5 dimensions:
```
Final Average of Averages: 0.16443500000000003
Standard Deviation: 0.008272440691839378
Runtime: 0.2020 seconds
```

= Problem 9/16/26
estimate integral two ways:

1. 

$
  I = integral _(-infinity) ^infinity e^(-x^2) d x
$
estimate with random numbers

- generate $x_n in [-K, K]$ (uniform and finite >> 1)
- calculate $e^(-x^2)$

$
  I approx sum _n e^(-x_n^2)
$

2. better algorithm

Metropolis, $p(x) >= 0$

$
  p(x)=A e^(-x^2)
$
$
  expval(x)=integral_(-infinity) ^infinity p(x) x space d x
$

steps:
+ pick $x_1$
+ generate $x_2 = x_1 + (2r_2-1) delta $ (where $delta$ is the step)
+ accept or reject $x_2$
  - calculate $frac(p(x_2),p(x_1))$
  - if ratio > 1, accept $x_2$; if ratio < 1, generate 2nd random number $z_2 in [0,1]$
    - if ratio > $z_2$, accept $x_2$
    - if not, reject $x_2$
+ make $x_3$


calculate the acceptance percentage


== 2D Metropolis and n-dim

$
  p(x,y) = e^(-(x^2+y^2))
$
$
  integral_(-infinity) ^infinity p(x) x space d x = pi
$
sequence: $(x_i,y_i) arrow (x_(i+1),y_(i+1))$

2-d Gaussian

$
  frac(p(x_(i+1),y_(i+1)),p(x_i,y_i))
$

10/7/26
calculate
$
  1/n sum e^(-y_n ^2)
$
10/14/26

$p(x)=c e^(-x^2)$

$integral p(x)=1$

$integral x p(x) space d x = 0$

$integral x^2 p(x) space d x !=0$

use Metropolis sequence $x_i$

$expval(x^2) approx 1/N sum (x_i)^2 $ is our estimator

find std $sigma$ and error $frac(sigma,sqrt(N))$

10/28

try overrelaxation

try batches of simulations and average error

think about code development/optimization or data analysis