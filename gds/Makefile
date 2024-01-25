main: python_gds.cu
	nvcc -Xcompiler -fPIC -shared -lcufile -L/usr/local/cuda/lib64/stubs -lcuda -o python_gds.so python_gds.cu

clean:
	rm -rf python_gds.so