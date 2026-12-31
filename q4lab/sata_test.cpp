// Linux integration check with a real file mapping and libllama's page hint function.
#include "../src/q4-sata.h"
#include <cassert>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

int main(int argc,char ** argv) {
    assert(argc==3);
    q4_sata s;
    assert(!s.load(argv[1],3,16));
    assert(s.load(argv[1],2,16));
    assert(s.predict(0,{0,1})==2 && s.predict(1,{0})==-1);
    int fd = open(argv[2],O_RDONLY);
    assert(fd>=0 && lseek(fd,0,SEEK_END)>=8192);
    auto p = (unsigned char *)mmap(nullptr,8192,PROT_READ,MAP_PRIVATE,fd,0);
    assert(p!=MAP_FAILED);
    s.index[258] = {{p,4096},{p+4096,4096}};
    s.index[259] = {{p,q4_sata::limit+1}};
    s.start();
    s.submit(1,3);
    assert(s.dropped==1);
    for (int i=0;i<10000;++i) {
        s.submit(1,2);
    }
    s.finish();
    assert(s.submitted>0 && s.issued==s.submitted && s.submitted+s.dropped==10001);
    assert(s.bytes<=4*q4_sata::limit);
    printf("submitted %llu, dropped %llu, bytes %llu\n",(unsigned long long)s.submitted,
           (unsigned long long)s.dropped,(unsigned long long)s.bytes);
    munmap(p,8192);
    close(fd);
}
