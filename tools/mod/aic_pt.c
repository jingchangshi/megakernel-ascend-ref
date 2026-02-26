#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <asm/io.h>
#include <linux/version.h>

// #define ARCH_A3
#ifdef ARCH_A3
#define A3_BASE_ADDR (0x200000000000ULL)
#define AICORE_REG_BASE (0x900000000ULL)    // AICore物理基地址
#define CHIP_ADDR_OFFSET (0x20000000000ULL)
#define DIE_ADDR_OFFSET  (0x10000000000ULL)
#define MAX_CHIP_NUM 16                      // 假设每节点最多8卡
#else
#define AICORE_REG_BASE (0x900000000ULL)    // AICore物理基地址
#define CHIP_ADDR_OFFSET (0x80000000000ULL) // 单卡物理地址偏移，卡N对应的物理地址为 N * CHIP_ADDR_OFFSET + AICORE_REG_BASE
#define MAX_CHIP_NUM 8                      // 假设每节点最多8卡
#endif

#define DEVICE_NAME "aic-pt"
#define MB (0x00100000UL)
#define MMAP_SIZE 200

#define REG_AIC_CORE_ADDR_OFFSET (0x400000ULL + 0x400000ULL)
#define REG_AIC_CORE_CUBE_VECTOR_OFFSET 0x100000ULL
#define REG_SPR_FAST_PATH_ENABLE 0x18
#define REG_SPR_FAST_PATH_CLOSE 0xF
#define PHYSICAL_AICORE_CNT 25


struct set_dev_id_arg {
    uint32_t dev_id;
};

struct set_aic_id_arg {
    uint32_t aic_id;
};

struct pk_dev_info {
    uint32_t dev_id;
    uint32_t aicore_cnt;
    uint32_t aicore_id[PHYSICAL_AICORE_CNT];
};

#define IOCTRL_SET_DEV_ID _IOWR('D', 1, struct set_dev_id_arg)
#define IOCTRL_SET_AIC_ID _IOWR('D', 2, struct set_aic_id_arg)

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
    struct pk_dev_info *info = filp->private_data;
    info->dev_id = arg.dev_id;
    // printk(KERN_EMERG "Set device id %ld\n", (long int)(info->dev_id));
    return 0;
}

static long ioctl_set_aic_id(struct file *filp, const void __user *from)
{
    struct set_aic_id_arg arg = { 0 };
    if (copy_from_user(&arg, from, sizeof(arg))) {
        return -EFAULT;
    }

    if (arg.aic_id >= PHYSICAL_AICORE_CNT) {
        return -EINVAL;
    }
    // 设置aic id
    struct pk_dev_info *info = filp->private_data;
    info->aicore_id[info->aicore_cnt++] = arg.aic_id;
    // printk("Set chip %d core id %ld at index %d\n", info->dev_id, (long int)(arg.aic_id), info->aicore_cnt);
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
        case IOCTRL_SET_AIC_ID:
            ret = ioctl_set_aic_id(filp, argp);
            break;
        default:
            return -ENOTTY; // 不支持的命令
    }

    return ret;
}

static int aicore_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct pk_dev_info *info = file->private_data;
    if (info == NULL) {
        return -ENOMEM;
    }
    u32 chip_id = info->dev_id;
#ifdef ARCH_A3
    u64 physical_addr = A3_BASE_ADDR + AICORE_REG_BASE + (chip_id / 2) * CHIP_ADDR_OFFSET + (chip_id % 2) * DIE_ADDR_OFFSET;
#else
    u64 physical_addr = AICORE_REG_BASE + chip_id * CHIP_ADDR_OFFSET;
#endif
    unsigned long flags = VM_IO | VM_DONTEXPAND | VM_DONTDUMP;
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 3, 0)
    vm_flags_set(vma, flags);
#else
    vma->vm_flags |= flags;
#endif
    return remap_pfn_range(vma, vma->vm_start, physical_addr >> PAGE_SHIFT, MMAP_SIZE * MB, pgprot_noncached(vma->vm_page_prot));
}

static int aicore_release(struct inode *inode, struct file *file) {
    /**
     * 当进程正常调用 close() 或被 kill -9 强制终止时，
     * 只要该文件的引用计数减为 0，内核就会执行到这里。
     */
    struct pk_dev_info *info = file->private_data;
    if (info == NULL) {
        return -ENOMEM;
    }
    u32 chip_id = info->dev_id;
#ifdef ARCH_A3
    u64 physical_addr = A3_BASE_ADDR + AICORE_REG_BASE + (chip_id / 2) * CHIP_ADDR_OFFSET + (chip_id % 2) * DIE_ADDR_OFFSET;
#else
    u64 physical_addr = AICORE_REG_BASE + chip_id * CHIP_ADDR_OFFSET;
#endif
    // printk("aicore_release chip_id %d pa %ld\n", chip_id, physical_addr);
    void __iomem *va = ioremap(physical_addr, MMAP_SIZE * MB);
    char *reg_base = 0;
    uint32_t core_id;
    int i;
    for (i = 0; i < info->aicore_cnt; ++i) {
        core_id = info->aicore_id[i];
        // printk("aicore_release chip %d core_id %d", chip_id, core_id);
        // aic
        reg_base = (char*)va + core_id * REG_AIC_CORE_ADDR_OFFSET;
        volatile uint32_t* d_aic = (volatile uint32_t*)((char*)reg_base + REG_SPR_FAST_PATH_ENABLE);
        // printk("core_id %d aicore_release d_aic %d", core_id, *d_aic);
        *d_aic = REG_SPR_FAST_PATH_CLOSE;
        // aiv 
        reg_base = (char*)va + core_id * REG_AIC_CORE_ADDR_OFFSET + (1ULL) * REG_AIC_CORE_CUBE_VECTOR_OFFSET;
        volatile uint32_t* d_aiv1 = (volatile uint32_t*)((char*)reg_base + REG_SPR_FAST_PATH_ENABLE);
        // printk("core_id %d aicore_release d_aiv1 %d", core_id, *d_aiv1);
        *d_aiv1 = REG_SPR_FAST_PATH_CLOSE;
        reg_base = (char*)va + core_id * REG_AIC_CORE_ADDR_OFFSET + (2ULL) * REG_AIC_CORE_CUBE_VECTOR_OFFSET;
        volatile uint32_t* d_aiv2 = (volatile uint32_t*)((char*)reg_base + REG_SPR_FAST_PATH_ENABLE);
        // printk("core_id %d aicore_release d_aiv2 %d", core_id, *d_aiv2);
        *d_aiv2 = REG_SPR_FAST_PATH_CLOSE;
    }
    iounmap(va);
    // 释放private_data
    if (info) {
        kfree(info);
        file->private_data = NULL;
    }
    return 0;
}

static int aicore_open(struct inode *inode, struct file *file)
{
    struct pk_dev_info *info;
    info = kmalloc(sizeof(struct pk_dev_info), GFP_KERNEL);
    if (info == NULL) {
        return -ENOMEM;
    }
    memset(info, 0, sizeof(struct pk_dev_info)); 
    file->private_data = info;
    return 0;
}


static const struct file_operations aicore_fops = {
    .owner = THIS_MODULE,
    .open = aicore_open,
    .mmap = aicore_mmap,
    .unlocked_ioctl = aicore_ioctl,
    .release = aicore_release,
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
