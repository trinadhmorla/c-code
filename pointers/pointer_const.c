#include <stdio.h>
int main(){

	int a = 1, b=2;
	int *p1 = &a;

	const int *p2 = &a;
//	*p2 = 3;
	p2 = &b;
	int * const p3 = &a;
	*p3 =4; 
//	*p3= &b;

printf("%d, %d, %d \n", *p1, *p2, *p3);
}
