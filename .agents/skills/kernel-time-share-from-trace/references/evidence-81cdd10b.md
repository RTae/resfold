diffusion window 12.707 s; replay kernel time 10.120 s over 20 steps (506.0 ms per step); once-kernel time 2.183 s; kernels 58235
 34.23%    173.18 ms/step  n/step=   24.0  _flash_fwd  | _flash_fwd
 31.78%    160.79 ms/step  n/step=  793.0  elementwise_kernel  | void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_noc
diffusion share of a whole run: [0.2906, 0.2916] mean 0.2911
diffusion share of a whole run: [0.2991, 0.2988] mean 0.2989
(query) if r['run_id'] in ('22131:4', '22131:6') and r['metric'] == 'time' and r['quantity'] == 'seconds' and r['forward'] == 'warm'