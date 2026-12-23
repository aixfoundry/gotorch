package main

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
)

func main() {
	fmt.Println("Available:", gpu.Available())
	t, _ := gotorch.New(make([]float32, 16), 4, 4)
	r, err := gpu.Resident(t)
	fmt.Println("Resident err:", err, "Dev!=nil:", r != nil && r.Impl.Dev != nil)
}
