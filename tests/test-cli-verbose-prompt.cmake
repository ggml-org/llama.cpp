function(run_cli output)
    execute_process(
        COMMAND "${CLI}" -m "${MODEL}" -ngl 0 -c 256 -t 2 -n 1 -st --simple-io --color off
            --chat-template chatml -sys "Tell a short story." -p "Once upon a time" ${ARGN}
        RESULT_VARIABLE result
        OUTPUT_VARIABLE stdout
        ERROR_VARIABLE stderr
        TIMEOUT 60
    )
    if (NOT result STREQUAL "0")
        message(FATAL_ERROR "llama-cli failed (${result}):\n${stdout}\n${stderr}")
    endif()
    set(${output} "${stdout}" PARENT_SCOPE)
endfunction()

set(prompt "<|im_start|>system\nTell a short story.<|im_end|>\n<|im_start|>user\nOnce upon a time<|im_end|>\n<|im_start|>assistant\n")

run_cli(normal)
string(FIND "${normal}" "${prompt}" pos)
if (NOT pos EQUAL -1)
    message(FATAL_ERROR "llama-cli printed the rendered prompt without --verbose-prompt:\n${normal}")
endif()

run_cli(verbose --verbose-prompt)
string(FIND "${verbose}" "${prompt}" pos)
if (pos EQUAL -1)
    message(FATAL_ERROR "llama-cli did not print the rendered prompt with --verbose-prompt:\n${verbose}")
endif()
