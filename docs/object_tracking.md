# World-coordinate tracking

`Tracker` maintains state $x=[p_x,p_y,v_x,v_y]^T$ and covariance P. For elapsed time dt, the constant-velocity transition has identity diagonal blocks and upper-right block dt I. The acceleration input matrix G stacks $(dt^2/2)I$ and $dt I$. Prediction is $x^-=Fx$, $P^-=FPF^T+9GG^T$. Measurement H selects XY, with $R=0.25I$.

Innovation $e=z-Hx^-$, covariance $S=HP^-H^T+R$. Candidate assignments must satisfy squared Mahalanobis distance $e^TS^{-1}e\le9.21$ and Euclidean distance <=5 m. Hungarian assignment selects one-to-one matches. The update uses $K=P^-H^TS^{-1}$, $x=x^-+Ke$, and Joseph covariance $(I-KH)P^-(I-KH)^T+KRK^T$.

Tracks start with zero velocity, confirm after three consecutive hits, and confirmed tracks expire after ten missed updates. Unconfirmed missed tracks are removed immediately. Speed is the norm of the estimated world XY velocity. Timestamp gaps affect dt; dropped input frames are not counted as explicit missed updates. `track_confirmed` in CSV is separate from camera association status. The asynchronous fusion benchmark does not measure identity or speed accuracy under drops.
