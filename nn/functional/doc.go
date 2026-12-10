// Package functional 是 torch.nn.functional 的 Go 函数面，惯例别名导入：
//
//	import F "github.com/aixfoundry/gotorch/nn/functional"
//
// torch 用户写 F.conv2d(x, w)，这里对应 F.Conv2d(x, w)（torch
// snake_case → gotorch PascalCase）。每个函数都是一行委托：实现全部
// 留在根包（内核与 record/backward 机制纠缠，物理迁出不可行），本包
// 仅按 torch.nn.functional 的命名与分组提供包级转发，签名与根包导出
// 逐字一致（泛型参数/参数序/返回值原样）。torch F 有而根包没有的
// 前向函数（如 mse_loss base、cross_entropy、bce、cosine_similarity）
// 不在此面，见任务报告缺失清单。nn 模块不经此包，直调根包同一实现。
package functional
