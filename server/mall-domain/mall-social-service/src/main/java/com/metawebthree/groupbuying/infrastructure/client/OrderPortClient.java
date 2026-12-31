package com.metawebthree.groupbuying.infrastructure.client;

import java.math.BigDecimal;

import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import com.metawebthree.common.generated.rpc.CloseOrderRequest;
import com.metawebthree.common.generated.rpc.CloseOrderResponse;
import com.metawebthree.common.generated.rpc.CreateOrderResponse;
import com.metawebthree.common.generated.rpc.CreatePromotionalOrderRequest;
import com.metawebthree.common.generated.rpc.GetPromotionalOrderRequest;
import com.metawebthree.common.generated.rpc.OrderService;
import com.metawebthree.common.generated.rpc.RefundOrderRequest;
import com.metawebthree.common.generated.rpc.RefundOrderResponse;
import com.metawebthree.common.security.PromotionOrderSigner;
import com.metawebthree.groupbuying.domain.ports.OrderPort;

@Component
public class OrderPortClient implements OrderPort {

    @DubboReference(check = false, lazy = true)
    private OrderService orderService;

    @Value("${promotion.order.signing-secret:}")
    private String signingSecret;

    @Override
    public Long createOrder(Long userId, Long productId, Long skuId, String skuCode,
            Integer quantity, BigDecimal amount, Long shippingAddressId,
            Long promotionId, String idempotencyKey, String remark) {
        long timestamp = System.currentTimeMillis();
        PromotionOrderSigner.Payload payload = new PromotionOrderSigner.Payload(
                userId, productId, skuId, skuCode, quantity, shippingAddressId,
                "GROUP_BUY", promotionId, amount, idempotencyKey, timestamp);
        String signature = PromotionOrderSigner.sign(signingSecret, payload);
        CreatePromotionalOrderRequest request = CreatePromotionalOrderRequest.newBuilder()
                .setUserId(userId)
                .setProductId(productId)
                .setSkuId(skuId)
                .setSkuCode(skuCode == null ? "" : skuCode)
                .setQuantity(quantity)
                .setShippingAddressId(shippingAddressId)
                .setPromotionType("GROUP_BUY")
                .setPromotionId(promotionId)
                .setUnitPrice(amount.stripTrailingZeros().toPlainString())
                .setIdempotencyKey(idempotencyKey)
                .setTimestamp(timestamp)
                .setSignature(signature)
                .setRemark(remark == null ? "" : remark)
                .build();
        CreateOrderResponse response;
        try {
            response = orderService.createPromotionalOrder(request);
        } catch (RuntimeException createError) {
            try {
                response = orderService.getPromotionalOrder(GetPromotionalOrderRequest.newBuilder()
                        .setUserId(userId)
                        .setPromotionType("GROUP_BUY")
                        .setPromotionId(promotionId)
                        .setIdempotencyKey(idempotencyKey)
                        .build());
                if (response == null || !response.getSuccess() || response.getOrderId() <= 0) {
                    createError.addSuppressed(new IllegalStateException("Group-buy promotional order was not found after create timeout"));
                    throw createError;
                }
            } catch (RuntimeException lookupError) {
                if (lookupError != createError) {
                    createError.addSuppressed(lookupError);
                }
                throw createError;
            }
        }
        if (response == null || !response.getSuccess() || response.getOrderId() <= 0) {
            throw new IllegalStateException(response == null ? "Group-buy order creation failed" : response.getMessage());
        }
        return response.getOrderId();
    }

    @Override
    public void refundOrder(Long orderId, Long userId, String reason) {
        RefundOrderResponse response = orderService.refundOrder(RefundOrderRequest.newBuilder()
                .setOrderId(orderId)
                .setUserId(userId)
                .setReason(reason)
                .build());
        if (response == null || !response.getSuccess()) {
            throw new IllegalStateException(response == null ? "Group-buy order refund failed" : response.getMessage());
        }
    }

    @Override
    public void cancelOrder(Long orderId) {
        CloseOrderResponse response = orderService.closeOrder(CloseOrderRequest.newBuilder()
                .setIds(String.valueOf(orderId))
                .setNote("Group-buy order compensation")
                .build());
        if (response == null || !response.getSuccess()) {
            throw new IllegalStateException(response == null ? "Group-buy order cancellation failed" : response.getMessage());
        }
    }

}
