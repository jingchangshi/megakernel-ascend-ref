# 定义内核源码路径（自动获取当前系统内核路径）
KDIR ?= /lib/modules/$(shell uname -r)/build
# 定义当前目录
PWD := $(shell pwd)
# 目标模块名称（需与源码中的模块名一致）
obj-m := aicore_reg_handler.o

# 默认编译规则
all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

# 清理规则
clean:
	rm -f *.ko *.o *.mod.o *.mod.c .*.cmd *.symvers modul* *.mod

