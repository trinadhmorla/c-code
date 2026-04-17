#include <stdio.h>



struct A { int x; int y;};
struct B { int x;  int y;};


int main(){


	int status = 0;
char *flag = (char *)&status;

*flag = 1;

if (status == 1)
	printf("okay \n");


struct A a = {10};
struct B *b = (struct B *)&a;

b->x = 20;
b->y =6;
printf("%d %d \n", a.x, a.y);

}
