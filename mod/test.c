#include <linux/module.h>
#include <linux/fs.h>
#include <linux/uaccess.h>
#include <linux/kprobe.h>

static struct kprobe kp = {
	//.symbol_name	= ,
};

// 模块初始化函数
static int __init driver_init(void) {
    return 0;
}

// 模块退出函数
static void __exit driver_exit(void) {
}

// 指定模块入口/出口
module_init(driver_init);
module_exit(driver_exit);