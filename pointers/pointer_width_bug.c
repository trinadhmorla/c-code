#include <stdio.h>
#include <stdint.h>
int main(){
	uint32_t reg = 0xAABBCCDD;
uint8_t *p = (uint8_t *)&reg;
printf("%x\n", *p);
}
