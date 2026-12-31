package com.metawebthree.live.interfaces.web;

import com.metawebthree.live.application.LiveApplicationService;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.live.domain.model.LiveRoom;
import com.metawebthree.live.domain.model.LiveProduct;
import com.metawebthree.live.domain.model.LiveComment;
import com.metawebthree.live.domain.model.LiveOrder;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/live/room")
public class LiveRoomController {

    private final LiveApplicationService liveApplicationService;

    public LiveRoomController(LiveApplicationService liveApplicationService) {
        this.liveApplicationService = liveApplicationService;
    }

    @GetMapping
    public Map<String, Object> getLiveRooms(
            @RequestParam(required = false) Integer pageNum,
            @RequestParam(required = false) Integer pageSize,
            @RequestParam(required = false) Integer status,
            @RequestParam(required = false) String roomName) {
        return liveApplicationService.getLiveRooms(pageNum, pageSize, status, roomName);
    }

    @PostMapping("/start")
    public LiveRoom startLiveRoom(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, Object> request) {
        return liveApplicationService.startLiveRoom(
                userId,
                Long.parseLong(String.valueOf(request.get("anchorId"))),
                String.valueOf(request.get("roomName")),
                String.valueOf(request.get("coverImage")),
                String.valueOf(request.get("description"))
        );
    }

    @PostMapping("/end/{roomId}")
    public LiveRoom endLiveRoom(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable Long roomId) {
        return liveApplicationService.endLiveRoom(userId, roomId);
    }

    @GetMapping("/{id}")
    public LiveRoom getLiveRoomById(@PathVariable Long id) {
        return liveApplicationService.getLiveRoomById(id);
    }

    @GetMapping("/anchor/{anchorId}")
    public List<LiveRoom> getLiveRoomsByAnchorId(@PathVariable Long anchorId) {
        return liveApplicationService.getLiveRoomsByAnchorId(anchorId);
    }

    @PostMapping("/product/attach")
    public LiveProduct attachProduct(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, Object> request) {
        return liveApplicationService.attachProduct(
                userId,
                Long.parseLong(String.valueOf(request.get("roomId"))),
                Long.parseLong(String.valueOf(request.get("productId"))),
                Long.parseLong(String.valueOf(request.get("price"))),
                Long.parseLong(String.valueOf(request.get("discountPrice"))),
                Integer.parseInt(String.valueOf(request.get("stock")))
        );
    }

    @GetMapping("/{roomId}/products")
    public List<LiveProduct> getLiveProductsByRoomId(@PathVariable Long roomId) {
        return liveApplicationService.getLiveProductsByRoomId(roomId);
    }

    @PostMapping("/comment")
    public LiveComment postComment(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestHeader(value = HeaderConstants.USER_NAME, required = false) String userName,
            @RequestBody Map<String, Object> request) {
        return liveApplicationService.postComment(
                Long.parseLong(String.valueOf(request.get("roomId"))),
                userId,
                userName == null ? "" : userName,
                String.valueOf(request.get("content"))
        );
    }

    @GetMapping("/{roomId}/comments")
    public List<LiveComment> getLiveCommentsByRoomId(@PathVariable Long roomId) {
        return liveApplicationService.getLiveCommentsByRoomId(roomId);
    }

    @PostMapping("/order/create")
    public LiveOrder createLiveOrder(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @RequestBody Map<String, Object> request) {
        return liveApplicationService.createLiveOrder(
                Long.parseLong(String.valueOf(request.get("roomId"))),
                Long.parseLong(String.valueOf(request.getOrDefault("liveProductId", request.get("productId")))),
                userId,
                Long.parseLong(String.valueOf(request.get("shippingAddressId"))),
                Integer.parseInt(String.valueOf(request.get("quantity"))),
                request.get("requestId") == null ? "" : String.valueOf(request.get("requestId"))
        );
    }

    @GetMapping("/{roomId}/orders")
    public List<LiveOrder> getLiveOrdersByRoomId(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable Long roomId) {
        return liveApplicationService.getLiveOrdersByRoomId(userId, roomId);
    }


    @PostMapping("/order/{liveOrderId}/cancel")
    public LiveOrder cancelLiveOrder(
            @RequestHeader(HeaderConstants.USER_ID) Long userId,
            @PathVariable Long liveOrderId) {
        return liveApplicationService.cancelLiveOrder(userId, liveOrderId);
    }

    @GetMapping({"/user/orders", "/user/{userId}/orders"})
    public List<LiveOrder> getLiveOrdersByUserId(
            @RequestHeader(HeaderConstants.USER_ID) Long userId) {
        return liveApplicationService.getLiveOrdersByUserId(userId);
    }
}