#include<stdio.h>
int main(){
	int x = 1;
	int *p = &x;
   	printf("value of x    : %d\n",   x);
    	printf("address of x  : %p\n",   (void *)&x);
    	printf("p holds       : %p\n",   (void *)p);   // same as above
    	printf("*p (deref)    : %d\n",   *p);           // follow the address → 42

    	*p = 100;   // write THROUGH the pointer
    	printf("x is now      : %d\n",   x);            // 100

    	// A pointer itself has an address too
    	int **pp = &p;
    	printf("address of p  : %p\n",   (void *)&p);
    	printf("pp holds      : %p\n",   (void *)pp);   // same
    	printf("*pp           : %p\n",   (void *)*pp);  // what p holds = address of x
    	printf("**pp          : %d\n",   **pp);          // 100

    	return 0;
}
