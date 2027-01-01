package com.metawebthree.order.interfaces.web;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.conditions.update.UpdateWrapper;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.Parameter;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.*;

import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.order.application.OrderApplicationService;
import com.metawebthree.order.application.OrderApplicationService.OrderCreateRequest;
import com.metawebthree.order.application.OrderApplicationService.OrderWithItems;
import com.metawebthree.order.application.OrderReturnApplicationService;
import com.metawebthree.order.domain.model.AdminOrderDO;
import com.metawebthree.order.domain.model.OrderReturnApply;
import com.metawebthree.order.infrastructure.persistence.mapper.AdminOrderMapper;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Slf4j
@RestController
@RequestMapping("/order")
public class OrderController {

    @Autowired
    private OrderApplicationService orderService;

    @Autowired
    private OrderReturnApplicationService returnService;

    @Autowired
    private AdminOrderMapper adminOrderMapper;

    @PostMapping({"/create", "/generateOrder"})
    public ApiResponse<Long> create(@RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody OrderCreateRequest request) {
        Long orderId = orderService.createOrder(userId, request.getRemark(), request.getItems(),
                request.getMemberReceiveAddressId(), request.getCouponId(), request.getUseIntegration());
        return ApiResponse.success(orderId);
    }

    @GetMapping({"/{id}", "/detail/{orderId}"})
    public ApiResponse<OrderWithItems> detail(@RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable("id") Long id) {
        return orderService.getOrderDetail(id, userId)
                .map(ApiResponse::success)
                .orElseGet(() -> ApiResponse.error(ResponseStatus.ORDER_NOT_FOUND));
    }

    @GetMapping("/list")
    public ApiResponse<?> list(
            @RequestHeader(name = HeaderConstants.USER_ID, required = false) Long userId,
            @RequestParam(defaultValue = "1") Integer pageNum,
            @RequestParam(defaultValue = "10") Integer pageSize,
            @RequestParam(required = false) String orderSn,
            @RequestParam(required = false) String receiverKeyword,
            @RequestParam(required = false) Integer status,
            @RequestParam(required = false) Integer orderType,
            @RequestParam(required = false) Integer sourceType,
            @RequestParam(required = false) String createTime) {
        if (userId != null) {
            var orders = orderService.listOrderDetailsByUser(userId, pageNum, pageSize, status);
            return ApiResponse.success(orders);
        }
        LambdaQueryWrapper<AdminOrderDO> wrapper = new LambdaQueryWrapper<>();
        if (orderSn != null && !orderSn.isEmpty()) {
            wrapper.eq(AdminOrderDO::getOrderSn, orderSn);
        }
        if (receiverKeyword != null && !receiverKeyword.isEmpty()) {
            wrapper.and(w -> w.like(AdminOrderDO::getReceiverName, receiverKeyword)
                    .or().like(AdminOrderDO::getReceiverPhone, receiverKeyword));
        }
        if (status != null) {
            wrapper.eq(AdminOrderDO::getStatus, status);
        }
        if (orderType != null) {
            wrapper.eq(AdminOrderDO::getOrderType, orderType);
        }
        if (sourceType != null) {
            wrapper.eq(AdminOrderDO::getSourceType, sourceType);
        }
        wrapper.orderByDesc(AdminOrderDO::getId);
        return ApiResponse.success(adminOrderMapper.selectPage(new Page<>(pageNum, pageSize), wrapper));
    }

    @PostMapping("/cancel/{id}")
    public ApiResponse<?> cancel(@RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable("id") Long id) {
        boolean cancelled = orderService.cancelOrder(id, userId);
        if (cancelled) {
            return ApiResponse.success();
        }
        return ApiResponse.error(ResponseStatus.ORDER_CANCEL_FAILED);
    }

    @PostMapping("/confirm-receive/{id}")
    public ApiResponse<?> confirmReceive(@RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable("id") Long id) {
        boolean confirmed = orderService.confirmReceive(id, userId);
        if (confirmed) {
            return ApiResponse.success();
        }
        return ApiResponse.error(ResponseStatus.ORDER_STATUS_INVALID);
    }

    @Operation(summary = "Query order logistics", description = "Get persisted logistics information for an order")
    @GetMapping("/{id}/logistics")
    public ApiResponse<Map<String, Object>> getLogistics(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable("id") Long id) {
        return orderService.getOrderDetail(id, userId)
                .map(order -> ApiResponse.success(Map.<String, Object>of("available", false)))
                .orElseGet(() -> ApiResponse.error(ResponseStatus.ORDER_NOT_FOUND));
    }

    @PostMapping("/delete/{id}")
    public ApiResponse<?> delete(@RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable("id") Long id) {
        boolean deleted = orderService.deleteOrder(id, userId);
        if (deleted) {
            return ApiResponse.success();
        }
        return ApiResponse.error(ResponseStatus.ORDER_NOT_FOUND);
    }

    @Operation(summary = "Generate order confirmation (checkout preview)",
            description = "Aggregates cart items, server-side prices, delivery addresses, coupons and points. "
                    + "Accepts an optional JSON array of cart item ids in the body.")
    @PostMapping("/generateConfirmOrder")
    public ApiResponse<OrderApplicationService.ConfirmOrderResult> generateConfirmOrder(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestParam(value = "couponId", required = false) Long couponId,
            @RequestParam(value = "useIntegration", required = false) Integer useIntegration,
            @RequestBody(required = false) List<Long> cartIds) {
        return ApiResponse.success(orderService.generateConfirmOrder(userId, cartIds, couponId, useIntegration));
    }

    @Operation(summary = "Apply for order refund", description = "Submit refund/return request")
    @PostMapping("/{id}/refund")
    public ApiResponse<?> applyRefund(@PathVariable("id") Long id,
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody OrderReturnApply apply) {
        OrderReturnApply newApply = OrderReturnApply.builder()
                .orderId(id)
                .orderNo(apply.getOrderNo())
                .productId(apply.getProductId())
                .returnAmount(apply.getReturnAmount())
                .returnName(apply.getReturnName())
                .returnPhone(apply.getReturnPhone())
                .reason(apply.getReason())
                .description(apply.getDescription())
                .proofPics(apply.getProofPics())
                .productPic(apply.getProductPic())
                .productName(apply.getProductName())
                .productBrand(apply.getProductBrand())
                .productAttr(apply.getProductAttr())
                .productCount(apply.getProductCount())
                .productPrice(apply.getProductPrice())
                .productRealPrice(apply.getProductRealPrice())
                .build();
        returnService.applyReturn(newApply);
        return ApiResponse.success();
    }

    @Operation(summary = "Query refund status", description = "Get order refund application status")
    @GetMapping("/{id}/refund/status")
    public ApiResponse<?> getRefundStatus(@PathVariable("id") Long id) {
        List<OrderReturnApply> refunds = returnService.listByOrder(String.valueOf(id));
        if (refunds == null || refunds.isEmpty()) {
            return ApiResponse.error(ResponseStatus.ORDER_NOT_FOUND);
        }
        return ApiResponse.success(refunds.get(0));
    }

    @PostMapping("/refund/{id}")
    public ApiResponse<?> refund(@RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable("id") Long id) {
        boolean refunded = orderService.refundOrder(id, userId);
        if (refunded) {
            return ApiResponse.success();
        }
        return ApiResponse.error(ResponseStatus.ORDER_STATUS_INVALID);
    }

    @Operation(summary = "Auto cancel timeout orders", description = "Cancel orders not paid within specified time")
    @PostMapping("/cancelTimeOutOrder")
    public ApiResponse<Integer> cancelTimeOutOrder(
            @Parameter(description = "Timeout in minutes, default 30") 
            @RequestParam(defaultValue = "30") Integer timeoutMinutes) {
        int count = orderService.cancelTimeOutOrder(timeoutMinutes);
        return ApiResponse.success(count);
    }

    @GetMapping("/micro-service-test")
    public String microServiceTest() {
        return "Order service is running";
    }

    // === Admin endpoints ===

    @Operation(summary = "Batch delivery")
    @PostMapping("/update/delivery")
    public ApiResponse<Void> updateDelivery(@RequestBody List<Map<String, Object>> deliveryList) {
        for (Map<String, Object> item : deliveryList) {
            Long orderId = Long.valueOf(String.valueOf(item.get("orderId")));
            String company = (String) item.get("deliveryCompany");
            String sn = (String) item.get("deliverySn");
            UpdateWrapper<AdminOrderDO> wrapper = new UpdateWrapper<AdminOrderDO>()
                    .eq("id", orderId)
                    .set("delivery_company", company)
                    .set("delivery_sn", sn)
                    .set("status", 2)
                    .set("order_status", "SHIPPED");
            if (item.containsKey("deliveryPhone")) wrapper.set("delivery_phone", item.get("deliveryPhone"));
            adminOrderMapper.update(null, wrapper);
        }
        return ApiResponse.success();
    }

    @Operation(summary = "Batch close orders")
    @PostMapping("/update/close")
    public ApiResponse<Void> updateClose(@RequestParam String ids, @RequestParam String note) {
        List<Long> idList = Arrays.stream(ids.split(","))
                .map(String::trim).map(Long::parseLong).collect(Collectors.toList());
        adminOrderMapper.update(null, new UpdateWrapper<AdminOrderDO>()
                .in("id", idList).set("status", 4).set("order_status", "CLOSED").set("note", note));
        return ApiResponse.success();
    }

    @Operation(summary = "Update receiver info")
    @PostMapping("/update/receiverInfo")
    public ApiResponse<Void> updateReceiverInfo(@RequestBody Map<String, Object> params) {
        Long orderId = Long.valueOf(String.valueOf(params.get("orderId")));
        UpdateWrapper<AdminOrderDO> wrapper = new UpdateWrapper<AdminOrderDO>().eq("id", orderId);
        if (params.containsKey("receiverName")) wrapper.set("receiver_name", params.get("receiverName"));
        if (params.containsKey("receiverPhone")) wrapper.set("receiver_phone", params.get("receiverPhone"));
        if (params.containsKey("receiverPostCode")) wrapper.set("receiver_post_code", params.get("receiverPostCode"));
        if (params.containsKey("receiverDetailAddress")) wrapper.set("receiver_detail_address", params.get("receiverDetailAddress"));
        if (params.containsKey("receiverProvince")) wrapper.set("receiver_province", params.get("receiverProvince"));
        if (params.containsKey("receiverCity")) wrapper.set("receiver_city", params.get("receiverCity"));
        if (params.containsKey("receiverRegion")) wrapper.set("receiver_region", params.get("receiverRegion"));
        if (params.containsKey("status")) {
            wrapper.set("status", params.get("status"));
            wrapper.set("order_status", toOrderStatus(params.get("status")));
        }
        adminOrderMapper.update(null, wrapper);
        return ApiResponse.success();
    }

    @Operation(summary = "Update order fee info")
    @PostMapping("/update/moneyInfo")
    public ApiResponse<Void> updateMoneyInfo(@RequestBody Map<String, Object> params) {
        Long orderId = Long.valueOf(String.valueOf(params.get("orderId")));
        UpdateWrapper<AdminOrderDO> wrapper = new UpdateWrapper<AdminOrderDO>().eq("id", orderId);
        if (params.containsKey("freightAmount")) wrapper.set("freight_amount", params.get("freightAmount"));
        if (params.containsKey("discountAmount")) wrapper.set("discount_amount", params.get("discountAmount"));
        if (params.containsKey("status")) {
            wrapper.set("status", params.get("status"));
            wrapper.set("order_status", toOrderStatus(params.get("status")));
        }
        adminOrderMapper.update(null, wrapper);
        return ApiResponse.success();
    }

    @Operation(summary = "Add order note")
    @PostMapping("/update/note")
    public ApiResponse<Void> updateNote(@RequestParam Long id, @RequestParam String note,
                                        @RequestParam(required = false) Integer status) {
        UpdateWrapper<AdminOrderDO> wrapper = new UpdateWrapper<AdminOrderDO>().eq("id", id).set("note", note);
        if (status != null) {
            wrapper.set("status", status);
            wrapper.set("order_status", toOrderStatus(status));
        }
        adminOrderMapper.update(null, wrapper);
        return ApiResponse.success();
    }

    @Operation(summary = "Batch delete orders")
    @PostMapping("/delete")
    public ApiResponse<Void> deleteOrders(@RequestParam String ids) {
        List<Long> idList = Arrays.stream(ids.split(","))
                .map(String::trim).map(Long::parseLong).collect(Collectors.toList());
        adminOrderMapper.update(null, new UpdateWrapper<AdminOrderDO>()
                .in("id", idList).set("delete_status", 1));
        return ApiResponse.success();
    }

    @Operation(summary = "Get order statistics", description = "Count orders by status and aggregate data")
    @GetMapping("/statistics")
    public ApiResponse<Map<String, Object>> getOrderStatistics() {
        Map<String, Object> statistics = new HashMap<>();
        
        // Count orders by status
        // Status: 0->PENDING; 1->PROCESSING; 2->SHIPPED; 3->DELIVERED; 4->CANCELLED; 5->INVALID
        Map<String, Integer> statusDistribution = new HashMap<>();
        
        // Get count for each status
        for (int status = 0; status <= 5; status++) {
            Long count = adminOrderMapper.selectCount(
                new LambdaQueryWrapper<AdminOrderDO>()
                    .eq(AdminOrderDO::getStatus, status)
                    .eq(AdminOrderDO::getDeleteStatus, 0)
            );
            String statusName = getStatusName(status);
            statusDistribution.put(statusName, count.intValue());
        }
        
        // Pending orders = PENDING(0) + PROCESSING(1)
        Long pendingOrders = adminOrderMapper.selectCount(
            new LambdaQueryWrapper<AdminOrderDO>()
                .in(AdminOrderDO::getStatus, 0, 1)
                .eq(AdminOrderDO::getDeleteStatus, 0)
        );
        
        // Total orders
        Long totalOrders = adminOrderMapper.selectCount(
            new LambdaQueryWrapper<AdminOrderDO>()
                .eq(AdminOrderDO::getDeleteStatus, 0)
        );
        
        statistics.put("statusDistribution", statusDistribution);
        statistics.put("pendingOrders", pendingOrders.intValue());
        statistics.put("totalOrders", totalOrders.intValue());
        
        return ApiResponse.success(statistics);
    }
    
    private String toOrderStatus(Object statusValue) {
        if (statusValue == null) return "CREATED";
        return switch (Integer.parseInt(String.valueOf(statusValue))) {
            case 1 -> "PAID";
            case 2 -> "SHIPPED";
            case 3 -> "COMPLETED";
            case 4 -> "CLOSED";
            case 5 -> "FAILED";
            default -> "CREATED";
        };
    }

    private String getStatusName(int status) {
        switch (status) {
            case 0: return "PENDING";
            case 1: return "PROCESSING";
            case 2: return "SHIPPED";
            case 3: return "DELIVERED";
            case 4: return "CANCELLED";
            case 5: return "INVALID";
            default: return "UNKNOWN";
        }
    }
}
