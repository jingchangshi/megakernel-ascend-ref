#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/module.h>
#include <linux/mm.h>
#include <asm/io.h>
#include <linux/version.h>

#define AICORE_REG_BASE (0x900000000ULL)    // AICore物理基地址
#define CHIP_ADDR_OFFSET (0x80000000000ULL) // 单卡物理地址偏移，卡N对应的物理地址为 N * CHIP_ADDR_OFFSET + AICORE_REG_BASE
#define MAX_CHIP_NUM 8                      // 假设每节点最多8卡
#define DEVICE_NAME "aic-pt"
#define MB (0x00100000UL)
#define MMAP_SIZE 200

static u32 G_CHIP_ID = 0;

static int aicore_mmap(struct file *file, struct vm_area_struct *vma)
{
    u64 physical_addr = AICORE_REG_BASE + G_CHIP_ID * CHIP_ADDR_OFFSET;
    printk("aicore_mmap physical_addr %llx\n", physical_addr);
    unsigned long flags = VM_IO | VM_DONTEXPAND | VM_DONTDUMP;
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, flags);
#else
    vma->vm_flags |= flags;
#endif

    vma->vm_page_prot = pgprot_device(vma->vm_page_prot);
    return remap_pfn_range(vma, vma->vm_start, physical_addr >> PAGE_SHIFT, MMAP_SIZE * MB, pgprot_noncached(vma->vm_page_prot));
}


struct set_dev_id_arg {
    uint32_t dev_id;
};

#define IOCTRL_SET_DEV_ID _IOWR('D', 1, struct set_dev_id_arg)

static long ioctl_set_dev_id(struct file *filp, const void __user *from)
{
    struct set_dev_id_arg arg = { 0 };
    if (copy_from_user(&arg, from, sizeof(arg))) {
        return -EFAULT;
    }

    if (arg.dev_id >= MAX_CHIP_NUM) {
        return -EINVAL;
    }
    // 设置device id
    G_CHIP_ID = arg.dev_id;
    printk("Set device id %ld\n", (long int)G_CHIP_ID);
    return 0;
}

/* 通过ioctl命令配置device id */
static long aicore_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    void __user *argp = (void __user *)arg;
    int ret = 0;

    // 检查用户空间指针是否有效
    if (!argp) {
        return -EINVAL;
    }

    switch (cmd) {
        case IOCTRL_SET_DEV_ID:
            ret = ioctl_set_dev_id(filp, argp);
            break;
        default:
            return -ENOTTY; // 不支持的命令
    }

    return ret;
}

static const struct file_operations aicore_fops = {
    .owner = THIS_MODULE,
    .mmap = aicore_mmap,
    .unlocked_ioctl = aicore_ioctl,
};

static struct miscdevice aicore_misc_device = {
    .minor = MISC_DYNAMIC_MINOR,
    .name = DEVICE_NAME,
    .fops = &aicore_fops,
    .mode = 0777,
};

static int __init aicore_init(void)
{
    printk(KERN_INFO "AI Cores loaded.\n");
    misc_register(&aicore_misc_device);
    return 0;
}

static void __exit aicore_exit(void)
{
    printk(KERN_INFO "AI Cores unloaded. Bye bye.\n");
    misc_deregister(&aicore_misc_device);
}

module_init(aicore_init);
module_exit(aicore_exit);

MODULE_AUTHOR("Huawei");
MODULE_DESCRIPTION("Expose the AI Cores' physical addresses to user space.");
MODULE_LICENSE("Huawei");
