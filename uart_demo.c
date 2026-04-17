/* uart_driver_demo.c — full pointer mechanics in driver context  */
/* Compiles on AArch64 Linux userspace; mirrors kernel patterns   */
/* gcc -O1 -Wall -Wextra -o uart_demo uart_driver_demo.c          */
 
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
 
/* ── Register layout ── */
#define UART_BASE_PHYS  0xFF030000
#define UART_REG_SIZE   0x100
#define UART_DR   0x00   /* Data Register     */
#define UART_SR   0x04   /* Status Register   */
#define UART_CR   0x08   /* Control Register  */
#define UART_IBRD 0x0C   /* Integer Baud Rate */
#define UART_FBRD 0x10   /* Fractional Baud   */
 
/* ── Simulated MMIO register block ── */
/* In a real driver: base = ioremap(UART_BASE_PHYS, UART_REG_SIZE) */
static uint32_t fake_hw_regs[8];  /* backing store for simulation  */
 
/* ── Per-device private structure ── */
struct uart_priv {
    void        *base;       /* MMIO virtual base (void* = byte arithmetic) */
    uint32_t     irq;
    uint32_t     baud;
    const char  *name;       /* pointer-to-const: name string is read-only  */
    void       (*tx_callback)(uint8_t byte);  /* function pointer callback  */
};
 
/* ── readl/writel simulation (volatile dereference + barrier) ── */
#define sim_readl(addr)       (*((volatile uint32_t *)(addr)))
#define sim_writel(val, addr) (*((volatile uint32_t *)(addr)) = (val))
 
/* ── Allocation (mirrors devm_kzalloc + ioremap pattern) ── */
int uart_alloc(struct uart_priv **out, uint32_t baud, const char *name)
{
    if (!out || !name) return -1;  /* NULL guard: pointer-to-pointer */
 
    struct uart_priv *p = calloc(1, sizeof(*p));
    if (!p) return -1;
 
    /* Simulate ioremap: use fake_hw_regs as our 'MMIO' region */
    p->base = fake_hw_regs;       /* void*: base address of register block */
    p->baud = baud;
    p->name = name;               /* const char*: no copy needed */
 
    *out = p;                     /* write allocated address into caller's ptr */
    return 0;
}
 
/* ── Hardware init using pointer arithmetic for offsets ── */
void uart_hw_init(struct uart_priv *priv)
{
    if (!priv || !priv->base) return;  /* defensive NULL check */
 
    /* Pointer arithmetic: base is void*, offsets in bytes   */
    sim_writel(0x00, priv->base + UART_CR);    /* disable UART */
    sim_writel(priv->baud, priv->base + UART_IBRD);
    sim_writel(0x70, priv->base + UART_CR);    /* enable TX+RX */
 
    printf("[%s] HW init: CR=0x%08x IBRD=%u\n",
           priv->name,
           sim_readl(priv->base + UART_CR),
           sim_readl(priv->base + UART_IBRD));
}
 
/* ── ISR callback: receives void* dev_id, casts back ── */
void uart_isr(int irq, void *dev_id)
{
    struct uart_priv *priv = dev_id;  /* void* → specific type */
    if (!priv) return;
 
    uint32_t sr = sim_readl(priv->base + UART_SR);
    printf("[%s] ISR: irq=%d SR=0x%08x\n", priv->name, irq, sr);
 
    /* If TX callback registered, invoke it */
    if (priv->tx_callback)
        priv->tx_callback(0x41);  /* send 'A' */
}
 
/* ── TX callback implementation ── */
static void my_tx_cb(uint8_t byte)
{
    printf("[TX] Sent: 0x%02x ('%c')\n", byte, byte);
}
 
/* ── Teardown: mirrors devm_ auto-release pattern ── */
void uart_free(struct uart_priv **priv_ptr)
{
    if (!priv_ptr || !*priv_ptr) return;
    /* iounmap((*priv_ptr)->base) — simulated by doing nothing here */
    free(*priv_ptr);
    *priv_ptr = NULL;   /* zero caller's pointer: prevent dangling */
}
 
/* ── Main: simulates probe → irq → remove ── */
int main(void)
{
    struct uart_priv *uart = NULL;  /* starts NULL */
 
    printf("=== UART Driver Pointer Demo ===\n\n");
 
    /* Probe: allocate and initialize */
    if (uart_alloc(&uart, 115200, "uart0") != 0) {
        fprintf(stderr, "alloc failed\n"); return 1;
    }
    printf("Allocated: uart @ %p\n", (void *)uart);
    printf("base      @ %p\n", uart->base);
    printf("name      @ %p → \"%s\"\n", (void*)uart->name, uart->name);
 
    /* Register callback (function pointer) */
    uart->tx_callback = my_tx_cb;
    printf("tx_callback registered @ %p\n\n", (void*)uart->tx_callback);
 
    /* Hardware init */
    uart_hw_init(uart);
 
    /* Simulate IRQ firing */
    printf("\n--- IRQ fires ---\n");
    uart_isr(140, uart);  /* void* cast at call site */
 
    /* Show register layout in memory */
    printf("\n--- Register addresses ---\n");
    printf("UART_DR  (+0x00): %p\n", uart->base + UART_DR);
    printf("UART_SR  (+0x04): %p\n", uart->base + UART_SR);
    printf("UART_CR  (+0x08): %p\n", uart->base + UART_CR);
    printf("UART_IBRD(+0x0C): %p\n", uart->base + UART_IBRD);
 
    /* Remove: free and zero pointer */
    uart_free(&uart);
    printf("\nAfter free: uart = %p (NULL = safe)\n", (void *)uart);
 
    return 0;
}

