#include "common.h"

int llama_server(int argc, char ** argv);

int main(int argc, char ** argv) {
    return llama_server(argc, common_process_title_init(argc, argv));
}
