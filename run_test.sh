export TRITON_CACHE_DIR=./cache
# Clear before launching any worker; ./cache is the Triton override above.
rm -rf -- "${HOME:?}/.triton/cache/" ./kernel_cache/* ./cache/ || exit 1
# export TRITON_DEBUG=1  
export PYTHONUNBUFFERED=1

# export LD_LIBRARY_PATH=/home/w30065384/packages/TileRT/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/home/l00842523/megakernel/megakernel_0707/output:$LD_LIBRARY_PATH
rm -rf plog
mkdir -p plog
export ASCEND_GLOBAL_LOG_LEVEL=0 
export ASCEND_PROCESS_LOG_PATH=./plog
ulimit -c unlimited

#==================== aicpu =================
# export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
# source /home/l00842523/megakernel/cann-8.5.0/set_env.sh
export ASCEND_TOOLKIT_HOME=/home/l00842523/cann_mega/9.0.0/cann-9.0.0-beta.1
source /home/l00842523/cann_mega/9.0.0/cann-9.0.0-beta.1/set_env.sh

echo $ASCEND_TOOLKIT_HOME

#=====================================================
# gdb --args python examples/mlp.py
# export ASCEND_RT_VISIBLE_DEVICES=11
export PATH=/home/w30065384/packages/examples/bin:$PATH 

which ccec
which hivmc
which bishengir-compile
python examples/ops/run_mega_matmul.py
# ./examples/matmul_exe
# python examples/layers/run_mega_swiglu_mlp.py