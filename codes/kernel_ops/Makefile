main:
	python setup.py install
	make test

test:
	python ../test_kernel_op.py > ../../log.log

.PHONY: clean
clean:
	-rm -rf kernel_op.egg-info
	-rm -rf build dist
