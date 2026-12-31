package com.metawebthree.live.infrastructure.client;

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
import com.metawebthree.live.domain.ports.OrderPort;

@Component
public class OrderClient implements OrderPort {

    @DubboReference(check = false, lazy = true)
    private OrderService orderService;

    @Value("${promotion.order.signing-secret:}")
    private String signingSecret;

    @Override
    public Long createOrder(Long userId, Long productId, Long skuId, String skuCode,
            Integer quantity, Long shippingAddressId, Long promotionId,
            BigDecimal unitPrice, String idempotencyKey) {
        long timestamp = System.currentTimeMillis();
        PromotionOrderSigner.Payload payload = new PromotionOrderSigner.Payload(
                userId, productId, skuId, skuCode, quantity, shippingAddressId,
                "LIVE", promotionId, unitPrice, idempotencyKey, timestamp);
        String signature = PromotionOrderSigner.sign(signingSecret, payload);
        CreatePromotionalOrderRequest request = CreatePromotionalOrderRequest.newBuilder()
                .setUserId(userId)
                .setProductId(productId)
                .setSkuId(skuId)
                .setSkuCode(skuCode == null ? "" : skuCode)
                .setQuantity(quantity)
                .setShippingAddressId(shippingAddressId)
                .setPromotionType("LIVE")
                .setPromotionId(promotionId)
                .setUnitPrice(unitPrice.stripTrailingZeros().toPlainString())
                .setIdempotencyKey(idempotencyKey)
                .setTimestamp(timestamp)
                .setSignature(signature)
                .setRemark("Live promotional order")
                .build();
        CreateOrderResponse response;
        try {
            response = orderService.createPromotionalOrder(request);
        } catch (RuntimeException createError) {
            try {
                response = orderService.getPromotionalOrder(GetPromotionalOrderRequest.newBuilder()
                        .setUserId(userId)
                        .setPromotionType("LIVE")
                        .setPromotionId(promotionId)
                        .setIdempotencyKey(idempotencyKey)
                        .build());
                if (response == null || !response.getSuccess() || response.getOrderId() <= 0) {
                    createError.addSuppressed(new IllegalStateException("Live promotional order was not found after create timeout"));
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
            throw new IllegalStateException(response == null ? "Live order creation failed" : response.getMessage());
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
            throw new IllegalStateException(response == null ? "Live order refund failed" : response.getMessage());
        }
    }

    @Override
    public void cancelOrder(Long orderId) {
        CloseOrderResponse response = orderService.closeOrder(CloseOrderRequest.newBuilder()
                .setIds(String.valueOf(orderId))
                .setNote("Live order compensation")
                .build());
        if (response == null || !response.getSuccess()) {
            throw new IllegalStateException(response == null ? "Live order cancellation failed" : response.getMessage());
        }
    }
}
